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
            const double gate = sigmoid(logits[3*index+1]);
            const double value = sigmoid(logits[3*index+2]);
            const double rho = gate*(1-value), eta = gate*value;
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
            const double dr = g[2]+prev_p*(rec-unres);
            const double de = g[3]+prev_o*(unres-rec);
            const double gate = rho+eta;
            dz[1] = (dr*rho+de*eta)*(1-gate);
            dz[2] = gate > 0 ? (de-dr)*rho*eta/gate : 0;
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
        for q, gate, value in trajectory.sigmoid().unbind():
            rho, eta = gate*(1-value), gate*value
            new = q.detach()
            p, omega = ((new + (1.-new) * (p*(1.-rho) + omega*eta)).clamp_max(1.),
                        (1.-new) * (p*rho + omega*(1.-eta)))
            result.append(torch.stack((q, p, rho, eta)))
    return torch.stack(result)


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.gate = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)

    def forward_batch_events(self, e, lengths, cached_cosines=None):
        """Return q, marginal Prefix p, correction rho and re-entry eta per step."""
        if cached_cosines is not None:
            raise ValueError("The current-step heads take only per-step features")
        lengths = tuple(int(n) for n in lengths)
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError("Expected one or more complete, nonempty trajectories")
        weights = torch.cat((self.step.weight, self.gate.weight, self.value.weight))
        biases = torch.cat((self.step.bias, self.gate.bias, self.value.bias))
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

def gate_loss(events, step, prefix, lengths):
    # Mark positions with a previous positive in the same trajectory.
    starts = torch.as_tensor(np.cumsum([0] + list(lengths[:-1])), device=prefix.device)
    prior = prefix.long().cumsum(0) - prefix.long()
    initial = prior[starts].repeat_interleave(
        torch.as_tensor(lengths, device=prefix.device), output_size=len(prefix))
    eligible = (prior > initial) & (step == 0)
    changed = (prefix != prefix.roll(1)).to(events)
    gate = (events[:, 2] + events[:, 3]).clamp(0, 1)
    loss = F.binary_cross_entropy(gate, changed, reduction="none")
    return (loss * eligible).sum() / eligible.sum().clamp_min(1)
