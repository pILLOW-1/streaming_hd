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


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)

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

def transition_ce(events, labels, lengths):
    """Directional event mass on every retained step. Prefix labels only select targets."""
    q, p, rho, eta = events.double().unbind(1)
    q = q.detach()
    device = events.device
    starts = np.cumsum([0] + list(lengths[:-1]))
    first = torch.as_tensor(np.repeat(starts, lengths), device=device)
    reset = torch.arange(len(q), device=device) == first
    prev = p.roll(1).masked_fill(reset, 0.)
    # p + omega = 1 - product(1-q). Form within-trajectory exclusive sums.
    if torch.are_deterministic_algorithms_enabled():
        prefix = torch.cat([q.new_zeros(1), (1.-q).clamp_min(1e-30).log().cpu().cumsum(0).to(device)])[:-1]
    else:
        prefix = torch.cat([q.new_zeros(1), (1.-q).clamp_min(1e-30).log().cumsum(0)])[:-1]
    mass = -torch.expm1(prefix - prefix[first])
    recovered = mass - prev
    up = (1.-prev)*q + (1.-q)*recovered*eta
    down = (1.-q)*prev*rho
    change = labels - labels.roll(1).masked_fill(reset, 0.)
    target = torch.where(change>0, up, torch.where(change<0, down, 1.-up-down))
    return -target.clamp_min(1e-12).log().mean()


def check_transition():
    """Check probabilities, resets, signed targets and gradients against a direct unroll."""
    x = torch.linspace(-2,2,33,device='cuda',dtype=torch.float64).view(11,3).requires_grad_()
    lengths = [4,1,6]
    y = x.new_tensor([1,1,0,1,0,0,1,0,0,1,1])
    z = _NativeFilter.apply(x,tuple(lengths))
    loss = transition_ce(z,y,lengths)
    g, = torch.autograd.grad(loss,x)
    terms=[]
    for block,lab in zip(x.split(lengths),y.split(lengths)):
        p=w=last=x.new_zeros(())
        for (q,r,e),c in zip(block.sigmoid(),lab):
            q=q.detach()
            a=(1-p)*q+(1-q)*w*e
            b=(1-q)*p*r
            hold=p*(q+(1-q)*(1-r))+(1-q)*((1-p-w)+w*(1-e))
            terms.append(-torch.stack((b,hold,a))[int(c-last)+1].log())
            p,w=q+(1-q)*(p*(1-r)+w*e),(1-q)*(p*r+w*(1-e))
            last=c
    gold=torch.stack(terms).mean()
    ref,=torch.autograd.grad(gold,x)
    torch.testing.assert_close(loss,gold,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(g,ref,atol=1e-9,rtol=1e-8)
    assert not g[:,0].count_nonzero() and g[:,1:].abs().sum()>0
    print('Transition gradients and resets PASS')
