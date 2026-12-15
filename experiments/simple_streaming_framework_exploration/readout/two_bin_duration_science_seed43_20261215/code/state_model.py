"""Three current-step linear heads and a parameter-free error-state filter."""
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
        double p = 0.0, omega = 0.0, a=0., r=0.;
        for (int64_t step = 0; step < lengths[row]; ++step, ++index) {
            const double q = sigmoid(logits[5*index]);
            const double rho = sigmoid(logits[5*index+1]+logits[5*index+3]*a);
            const double eta = sigmoid(logits[5*index+2]+logits[5*index+4]*r);
            const double new_p = q + (1.0-q) * (p*(1.0-rho) + omega*eta);
            const double next_o = (1.-q)*(p*rho+omega*(1.-eta));

            a=std::log(2.)*(q*(1-p)+(1-q)*omega*eta)+std::log(3.)*p*(1-(1-q)*rho);
            r=(1-q)*(std::log(2.)*p*rho+std::log(3.)*omega*(1-eta));
            recovered[5*index+3]=logits[5*index+3]; recovered[5*index+4]=logits[5*index+4]; recovered[5*index+1]=a; recovered[5*index+2]=r;
            omega = (1.0-q) * (p*rho + omega*(1.0-eta));
            p = std::min(1.0, new_p);
            double* out = outputs + 4*index;
            out[0] = q; out[1] = p; out[2] = rho; out[3] = eta;
            recovered[5*index] = omega;
        }
    }
}

extern "C" void filter_backward(int trajectories, const int64_t* lengths,
        const double* outputs, const double* recovered, const double* upstream,
        double* d_logits) {
    int64_t start = 0;
    for (int row = 0; row < trajectories; ++row) {
        double gp=0,go=0,ga=0,gb=0;
        for (int64_t k = lengths[row]; k-- > 0;) {
            const int64_t index = start + k;
            const double* out = outputs + 4*index;
            const double* g = upstream + 4*index;
            const double q = out[0], rho = out[2], eta = out[3];
            const double prev_p = k ? outputs[4*(index-1)+1] : 0.0;
            const double prev_o = k ? recovered[5*(index-1)] : 0.0;

            const double l=std::log(2.),h=std::log(3.),s=1-q;
            const double a=k?recovered[5*(index-1)+1]:0.,b=k?recovered[5*(index-1)+2]:0.;
            double U=gp+g[1],R=go;
            double dr=(g[2]+s*prev_p*(R-U-ga*h+gb*l))*rho*(1-rho);
            double de=(g[3]+s*prev_o*(U-R+ga*l-gb*h))*eta*(1-eta);
            double* dz=d_logits+5*index;
            dz[0]=g[0]*q*s;dz[1]=dr;dz[2]=de;dz[3]=a*dr;dz[4]=b*de;
            gp=s*((1-rho)*U+rho*R)+ga*(h*(1-s*rho)-l*q)+gb*l*s*rho;
            go=s*(eta*U+(1-eta)*R+ga*l*eta+gb*h*(1-eta));
            ga=dr*recovered[5*index+3];gb=de*recovered[5*index+4];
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
    return lib


class _NativeFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, lengths):
        sizes = np.asarray(lengths, dtype=np.int64)
        z = logits.detach().to("cpu", torch.float64).contiguous().numpy()
        events = np.empty((len(z), 4), dtype=np.float64)
        recovered = np.empty((len(z),5), dtype=np.float64)
        native_kernel().filter_forward(len(sizes), sizes.ctypes.data, z.ctypes.data,
                                       events.ctypes.data, recovered.ctypes.data)
        ctx.saved_arrays = sizes, events, recovered
        ctx.device, ctx.dtype = logits.device, logits.dtype
        return torch.from_numpy(events).to(logits)

    @staticmethod
    def backward(ctx, upstream):
        sizes, events, recovered = ctx.saved_arrays
        g = upstream.detach().to("cpu", torch.float64).contiguous().numpy()
        dz = np.empty((len(events), 5), dtype=np.float64)
        native_kernel().filter_backward(len(sizes), sizes.ctypes.data, events.ctypes.data,
                                        recovered.ctypes.data, g.ctypes.data, dz.ctypes.data)
        return torch.from_numpy(dz).to(device=ctx.device, dtype=ctx.dtype), None


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        self.duration = nn.Parameter(torch.zeros(2))

    def forward_batch_events(self, e, lengths, cached_cosines=None, teacher=None):
        """Return q, marginal Prefix p, correction rho and re-entry eta per step."""
        if cached_cosines is not None:
            raise ValueError("The current-step heads take only per-step features")
        lengths = tuple(int(n) for n in lengths)
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError("Expected one or more complete, nonempty trajectories")
        weights = torch.cat((self.step.weight, self.recovery.weight, self.reentry.weight))
        biases = torch.cat((self.step.bias, self.recovery.bias, self.reentry.bias))
        logits = F.linear(e, weights, biases)

        if teacher is None:
            z=torch.cat((logits,self.duration.expand(len(e),2)),1)
        else:
            z=F.pad(torch.cat((logits[:,:1],logits[:,1:]+self.duration*teacher),1),(0,2))
        return _NativeFilter.apply(z,lengths)

    def forward_batch(self, e, lengths):
        return self.forward_batch_events(e, lengths)[:, :2]

    def forward_traj(self, e):
        return self.forward_batch(e, [len(e)])

    forward = forward_traj


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction="sum") / len(targets)

def prior_log_age(labels):
    a=r=0
    result=[]
    for v in labels:
        result.append((a,r))
        if v==1:
            a,r=a+1,0
        elif v==0:
            a,r=0,r+1 if a or r else 0
        else:
            raise ValueError("Expected binary retained Prefix target")
    return np.log1p(np.asarray(result,dtype=np.float32))

def verify():
    import math
    z=torch.linspace(-1.8,1.2,45,dtype=torch.double).reshape(9,5).requires_grad_()
    v=torch.sin(torch.arange(36,dtype=torch.double)).reshape(9,4)
    o=_NativeFilter.apply(z,[6,3]);out=[]
    for row in (z[:6],z[6:]):
        x=y=a=b=0.
        for l in row:
            q=l[0].sigmoid();g=q.detach()
            r=(l[1]+a*l[3]).sigmoid();e=(l[2]+b*l[4]).sigmoid()
            un=g*(1-x)+(1-g)*y*e;us=x*(1-(1-g)*r)
            rn=(1-g)*x*r;rs=(1-g)*y*(1-e)
            a=un*math.log(2)+us*math.log(3);b=rn*math.log(2)+rs*math.log(3)
            x=un+us;y=rn+rs
            out.append(torch.stack([q,x,r,e]))
    ref=torch.stack(out)
    torch.testing.assert_close(ref,o,rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(torch.autograd.grad((o*v).sum(),z)[0],torch.autograd.grad((ref*v).sum(),z)[0],rtol=1e-10,atol=1e-10)
    print('age forward and backward verified',flush=True)
