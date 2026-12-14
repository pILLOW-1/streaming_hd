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
        double p = 0.0, omega = 0.0, slow = 0.0;
        for (int64_t step = 0; step < lengths[row]; ++step, ++index) {
            const double q = sigmoid(logits[4*index]);
            const double rho = sigmoid(logits[4*index+1]);
            const double eta = sigmoid(logits[4*index+2]);
            const double a=logits[4*index+3];
            const double new_p = q + (1.0-q) * (p*(1.0-rho) + (omega+0.05*slow)*eta);
            slow = (1-q)*(a*p*rho + slow*(1-0.05*eta));
            omega = (1.0-q) * ((1-a)*p*rho + omega*(1.0-eta));
            p = std::min(1.0, new_p);
            double* out = outputs + 4*index;
            out[0] = q; out[1] = p; out[2] = rho; out[3] = eta;
            recovered[3*index] = omega; recovered[3*index+1] = slow; recovered[3*index+2]=a;
        }
    }
}

extern "C" void filter_backward(int trajectories, const int64_t* lengths,
        const double* outputs, const double* recovered, const double* upstream,
        double* d_logits) {
    int64_t start = 0;
    for (int row = 0; row < trajectories; ++row) {
        double gp = 0.0, go = 0.0, gs = 0.0;
        for (int64_t k = lengths[row]; k-- > 0;) {
            const int64_t index = start + k;
            const double* out = outputs + 4*index;
            const double* g = upstream + 4*index;
            const double q = out[0], rho = out[2], eta = out[3];
            const double prev_p = k ? outputs[4*(index-1)+1] : 0.0;
            const double prev_o = k ? recovered[3*(index-1)] : 0.0;
            const double prev_s=k ? recovered[3*(index-1)+1] : 0.0;
            const double a=recovered[3*index+2], rs=gs*(1-q);
            const double unres = (gp+g[1])*(1.0-q), rec = go*(1.0-q);
            double* dz = d_logits + 4*index;
            // q enters both transitions through stop-gradient. Only its own
            // output contributes to its logit, including at the first step.
            dz[0] = g[0]*q*(1.0-q);
            dz[1] = (g[2]+prev_p*((1-a)*rec+a*rs-unres))*rho*(1.0-rho);
            dz[2] = (g[3]+prev_o*(unres-rec)+0.05*prev_s*(unres-rs))*eta*(1.0-eta);
            dz[3] = prev_p*rho*(rs-rec);
            gp = unres*(1.0-rho) + ((1-a)*rec+a*rs)*rho;
            gs = unres*0.05*eta + rs*(1-0.05*eta);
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
    return lib


class _NativeFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, lengths):
        sizes = np.asarray(lengths, dtype=np.int64)
        z = logits.detach().to("cpu", torch.float64).contiguous().numpy()
        events = np.empty((len(z), 4), dtype=np.float64)
        recovered = np.empty((len(z),3), dtype=np.float64)
        native_kernel().filter_forward(len(sizes), sizes.ctypes.data, z.ctypes.data,
                                       events.ctypes.data, recovered.ctypes.data)
        ctx.saved_arrays = sizes, events, recovered
        ctx.device, ctx.dtype = logits.device, logits.dtype
        return torch.from_numpy(events).to(logits)

    @staticmethod
    def backward(ctx, upstream):
        sizes, events, recovered = ctx.saved_arrays
        g = upstream.detach().to("cpu", torch.float64).contiguous().numpy()
        dz = np.empty((len(events), 4), dtype=np.float64)
        native_kernel().filter_backward(len(sizes), sizes.ctypes.data, events.ctypes.data,
                                        recovered.ctypes.data, g.ctypes.data, dz.ctypes.data)
        return torch.from_numpy(dz).to(device=ctx.device, dtype=ctx.dtype), None


def reference(z,lengths):
    rows=[]
    for seq in z.split(lengths):
        p=f=s=z.new_zeros(())
        for row in seq:
            q,r,h=row[:3].sigmoid()
            a=row[3]
            b=q.detach()
            p,f,s=(b+(1-b)*(p*(1-r)+f*h+s*.05*h),
                   (1-b)*((1-a)*p*r+f*(1-h)),
                   (1-b)*(a*p*r+s*(1-.05*h)))
            rows.append(torch.stack((q,p,r,h)))
    return torch.stack(rows)


class StateModel(nn.Module):
    def __init__(self, width, arm='E3'):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        assert arm in ('E1','E2','E3')
        if arm=='E3':self.theta=nn.Parameter(torch.zeros(()))
        self.fixed=1. if arm=='E1' else .5

    def alpha(self):
        return self.theta.sigmoid() if hasattr(self,'theta') else self.step.weight.new_tensor(self.fixed)

    def forward_batch_events(self, e, lengths, cached_cosines=None):
        """Return q, marginal Prefix p, correction rho and re-entry eta per step."""
        if cached_cosines is not None:
            raise ValueError("The current-step heads take only per-step features")
        lengths = tuple(int(n) for n in lengths)
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError("Expected one or more complete, nonempty trajectories")
        weights = torch.cat((self.step.weight, self.recovery.weight, self.reentry.weight))
        biases = torch.cat((self.step.bias, self.recovery.bias, self.reentry.bias))
        logits = F.linear(e, weights, biases)
        logits=torch.cat((logits,self.alpha().expand(len(e),1)),dim=1)
        if native_kernel() is not None:
            return _NativeFilter.apply(logits, lengths)
        return reference(logits.to("cpu", torch.float64), lengths).to(logits)

    def forward_batch(self, e, lengths):
        return self.forward_batch_events(e, lengths)[:, :2]

    def forward_traj(self, e):
        return self.forward_batch(e, [len(e)])

    forward = forward_traj


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction="sum") / len(targets)
