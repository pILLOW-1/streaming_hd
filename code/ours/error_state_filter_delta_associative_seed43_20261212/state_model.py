"""Frozen current-step heads with associative Delta memory and a parameter-free error-state filter."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_SOURCE = r"""
#include <algorithm>
extern "C" void memory(int B,const int64_t* lens,const float* x,float* z,float* saved,const float* dz,float* dx){
    int start=0;
    for(int b=0;b<B;b++){
        float M[1024]={};
        for(int j=0;j<lens[b];j++){
            int t=start+(dz?lens[b]-1-j:j);
            auto k=x+t*97,r=k+32,v=k+64;
            float beta=k[96];
            for(int i=0;i<32;i++){
                auto row=M+32*i;
                auto old=saved+t*1024+i*32;
                if(!dz){
                    float y=0,p=0;
                    for(int h=0;h<32;h++){
                        old[h]=row[h]; y+=row[h]*r[h]; p+=row[h]*k[h];
                    }
                    z[t*32+i]=y;
                    for(int h=0;h<32;h++) row[h]+=beta*(v[i]-p)*k[h];
                }else{
                    auto g=dx+t*97;
                    float diff=v[i], dot=0,dy=dz[t*32+i];
                    for(int h=0;h<32;h++){diff-=old[h]*k[h]; dot+=row[h]*k[h];}
                    g[96]+=diff*dot;
                    g[64+i]=beta*dot;
                    for(int h=0;h<32;h++){
                        g[h]+=beta*(diff*row[h]-dot*old[h]);
                        g[h+32]+=dy*old[h];
                        row[h]+=dy*r[h]-beta*dot*k[h];
                    }
                }
            }
        }
        start+=lens[b];
    }
}

#include <cmath>
#include <cstdint>

inline double sigmoid(double z) {
    const double a = std::exp(-std::abs(z));
    return z >= 0.0 ? 1.0 / (1.0 + a) : a / (1.0 + a);
}

extern "C" void filter_forward(int trajectories, const int64_t* lengths,
        const double* logits, double* outputs, double* recovered) {
    int64_t index = 0;
    for (int row = 0; row < trajectories; ++row) {
        double p = 0.0, omega = 0.0;
        for (int64_t step = 0; step < lengths[row]; ++step, ++index) {
            const double q = sigmoid(logits[3*index]);
            const double rho = sigmoid(logits[3*index+1]);
            const double eta = sigmoid(logits[3*index+2]);
            const double new_p = q + (1.0-q) * (p*(1.0-rho) + omega*eta);
            omega = (1.0-q) * (p*rho + omega*(1.0-eta));
            p = std::min(1.0, new_p);
            double* out = outputs + 4*index;
            out[0] = q; out[1] = p; out[2] = rho; out[3] = eta;
            recovered[index] = omega;
        }
    }
}

extern "C" void filter_backward(int trajectories, const int64_t* lengths,
        const double* outputs, const double* recovered, const double* upstream,
        double* d_logits) {
    int64_t start = 0;
    for (int row = 0; row < trajectories; ++row) {
        double gp = 0.0, go = 0.0;
        for (int64_t k = lengths[row]; k-- > 0;) {
            const int64_t index = start + k;
            const double* out = outputs + 4*index;
            const double* g = upstream + 4*index;
            const double q = out[0], rho = out[2], eta = out[3];
            const double prev_p = k ? outputs[4*(index-1)+1] : 0.0;
            const double prev_o = k ? recovered[index-1] : 0.0;
            const double unres = (gp+g[1])*(1.0-q), rec = go*(1.0-q);
            double* dz = d_logits + 3*index;
            // q enters both transitions through stop-gradient. Only its own
            // output contributes to its logit, including at the first step.
            dz[0] = g[0]*q*(1.0-q);
            dz[1] = (g[2]+prev_p*(rec-unres))*rho*(1.0-rho);
            dz[2] = (g[3]+prev_o*(unres-rec))*eta*(1.0-eta);
            gp = unres*(1.0-rho) + rec*rho;
            go = unres*eta + rec*(1.0-eta);
        }
        start += lengths[row];
    }
}
"""


@lru_cache(maxsize=1)
def native_kernel():
    """Build the small CPU recurrence once per host and source version."""
    if sys.platform != "linux":
        return None
    import fcntl
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return None
    identity = hashlib.sha256(_SOURCE.encode()).hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / f"simple-events-{os.getuid()}-{identity}"
    root.mkdir(mode=0o700, exist_ok=True)
    library = root / "filter.so"
    with (root / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            source = root / "filter.cpp"
            source.write_text(_SOURCE)
            temporary = library.with_suffix(".building")
            subprocess.run([compiler, "-std=c++11", "-O3", "-fPIC", "-shared",
                            str(source), "-o", str(temporary)], check=True, capture_output=True)
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    for func, count in ((lib.filter_forward, 4), (lib.filter_backward, 5)):
        func.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * count
        func.restype = None
    lib.memory.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6
    lib.memory.restype=None
    return lib


class _NativeFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, lengths):
        sizes = np.asarray(lengths, dtype=np.int64)
        z = logits.detach().to("cpu", torch.float64).contiguous().numpy()
        events = np.empty((len(z), 4), dtype=np.float64)
        recovered = np.empty(len(z), dtype=np.float64)
        native_kernel().filter_forward(len(sizes), sizes.ctypes.data, z.ctypes.data,
                                       events.ctypes.data, recovered.ctypes.data)
        ctx.saved_arrays = sizes, events, recovered
        ctx.device, ctx.dtype = logits.device, logits.dtype
        return torch.from_numpy(events).to(logits)

    @staticmethod
    def backward(ctx, upstream):
        sizes, events, recovered = ctx.saved_arrays
        g = upstream.detach().to("cpu", torch.float64).contiguous().numpy()
        dz = np.empty((len(events), 3), dtype=np.float64)
        native_kernel().filter_backward(len(sizes), sizes.ctypes.data, events.ctypes.data,
                                        recovered.ctypes.data, g.ctypes.data, dz.ctypes.data)
        return torch.from_numpy(dz).to(device=ctx.device, dtype=ctx.dtype), None


def torch_filter(logits, lengths):
    """Autograd implementation for platforms without the native scanner."""
    result = []
    for trajectory in logits.split(lengths):
        p = omega = logits.new_zeros(())
        for q, rho, eta in trajectory.sigmoid().unbind():
            new = q.detach()
            p, omega = ((new + (1.-new) * (p*(1.-rho) + omega*eta)).clamp_max(1.),
                        (1.-new) * (p*rho + omega*(1.-eta)))
            result.append(torch.stack((q, p, rho, eta)))
    return torch.stack(result)


class Memory(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lengths):
        lens=np.array(lengths,dtype=np.int64)
        data=x.detach().cpu().contiguous().numpy()
        assert data.dtype==np.float32 and data.shape==(sum(lengths),97)
        saved=np.empty((len(x),1024),np.float32)
        z=np.empty((len(x),32),np.float32)
        native_kernel().memory(len(lens),lens.ctypes.data,data.ctypes.data,z.ctypes.data,saved.ctypes.data,None,None)
        ctx.arrays=(lens,data,saved)
        return torch.from_numpy(z).to(x)

    @staticmethod
    def backward(ctx,dz):
        lens,data,saved=ctx.arrays
        grad=dz.cpu().contiguous().numpy()
        dx=np.zeros_like(data)
        native_kernel().memory(len(lens),lens.ctypes.data,data.ctypes.data,None,saved.ctypes.data,grad.ctypes.data,dx.ctypes.data)
        return torch.from_numpy(dx).to(dz),None


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        self.requires_grad_(False)
        self.project=nn.Linear(width,97,bias=False)
        self.readout=nn.Linear(32,3,bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward_batch_events(self, e, lengths, cached_cosines=None):
        """Return q, marginal Prefix p, correction rho and re-entry eta per step."""
        if cached_cosines is not None:
            raise ValueError("The current-step heads take only per-step features")
        lengths = tuple(int(n) for n in lengths)
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError("Expected one or more complete, nonempty trajectories")
        weights = torch.cat((self.step.weight, self.recovery.weight, self.reentry.weight))
        biases = torch.cat((self.step.bias, self.recovery.bias, self.reentry.bias))
        k,r,v,b=self.project(e).split([32,32,32,1],dim=1)
        x=torch.cat((F.normalize(k),F.normalize(r),v.tanh(),b.sigmoid()),1)
        logits = F.linear(e, weights, biases)+self.readout(Memory.apply(x,lengths))
        if native_kernel() is not None:
            return _NativeFilter.apply(logits, lengths)
        return torch_filter(logits.to("cpu", torch.float64), lengths).to(logits)

    def forward_batch(self, e, lengths):
        return self.forward_batch_events(e, lengths)[:, :2]

    def forward_traj(self, e):
        return self.forward_batch(e, [len(e)])

    forward = forward_traj


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction="sum") / len(targets)
