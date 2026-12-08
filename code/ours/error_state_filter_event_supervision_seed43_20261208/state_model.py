"""Three event heads with separate Step and Prefix supervision.

Smaller dense projections run in PyTorch. A whole batch of independent causal
recurrences and its stop-gradient vector-Jacobian product use a single CPU kernel call.
Cosines depend only on frozen input features and can be reused across epochs.
"""
import ctypes
import hashlib
import math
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
#include <vector>

static inline double sigmoid(double z) {
    const double e = std::exp(-std::abs(z));
    return z >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

enum { Q, P, O, RHO, ETA, S, LOG_Q, D_S_LAMBDA, STRIDE };

extern "C" void filter_forward(int trajectories, const int64_t* lengths,
        const float* const* cosines, const double* logits, const double* params,
        double* state, double* outputs) {
    const double alpha = params[0], beta_r = params[1], beta_e = params[2], lambda = params[3];
    int64_t offset = 0;
    for (int row = 0; row < trajectories; ++row) {
        const int64_t n = lengths[row];
        double* base = state + STRIDE * offset;
        std::vector<double> terms(n);
        double prev_p = 0.0, prev_o = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            const float* cosine = cosines[row] + t*n;
            double match = 0.0, d_match_lambda = 0.0;
            if (t) {
                double largest = -INFINITY;
                for (int64_t j = 0; j < t; ++j) {
                    terms[j] = base[STRIDE*j + LOG_Q] + lambda * cosine[j];
                    largest = std::max(largest, terms[j]);
                }
                double mass = 0.0, weighted_cosine = 0.0;
                for (int64_t j = 0; j < t; ++j) {
                    const double w = std::exp(terms[j] - largest);
                    mass += w;
                    weighted_cosine += w * cosine[j];
                }
                match = (largest + std::log(mass)) / lambda;
                // History scores are detached. Only the transition heads can
                // train lambda, so its local derivative is all backward needs.
                d_match_lambda = (weighted_cosine / mass - match) / lambda;
            }
            const double* z = logits + 3*(offset+t);
            const double step_logit = z[0] - alpha * prev_p * match;
            const double q = sigmoid(step_logit);
            const double rho = sigmoid(z[1] + beta_r * match);
            const double eta = sigmoid(z[2] + beta_e * match);
            const double kappa = prev_p*(1.0-rho) + prev_o*eta;
            const double p = std::min(1.0, q + (1.0-q) * kappa);
            const double o = (1.0-q) * (prev_p*rho + prev_o*(1.0-eta));
            double* st = base + STRIDE*t;
            st[Q]=q; st[P]=p; st[O]=o; st[RHO]=rho; st[ETA]=eta; st[S]=match;
            st[LOG_Q] = std::min(step_logit, 0.0) - std::log1p(std::exp(-std::abs(step_logit)));
            st[D_S_LAMBDA] = d_match_lambda;
            double* events = outputs + 4*(offset+t);
            events[0] = q;
            events[1] = p;
            events[2] = rho;
            events[3] = eta;
            prev_p=p; prev_o=o;
        }
        offset += n;
    }
}

extern "C" void filter_backward(int trajectories, const int64_t* lengths,
        const double* state, const double* params,
        const double* upstream, double* d_logits, double* d_params) {
    const double beta_r = params[1], beta_e = params[2];
    int64_t offset = 0;
    for (int row = 0; row < trajectories; ++row) {
        const int64_t n = lengths[row];
        const double* base = state + STRIDE*offset;
        double carry_p = 0.0, carry_o = 0.0;
        for (int64_t t = n; t-- > 0;) {
            const double* st = base + STRIDE*t;
            const double q=st[Q], rho=st[RHO], eta=st[ETA], match=st[S];
            const double prev_p = t ? st[P-STRIDE] : 0.0;
            const double prev_o = t ? st[O-STRIDE] : 0.0;
            const double* g = upstream + 4*(offset+t);
            const double gp = g[1] + carry_p;
            const double gk = (1.0-q)*gp;
            const double gh = (1.0-q)*carry_o;
            // q is detached both as a history prior and in state transitions.
            const double gz_q = g[0] * q * (1.0-q);
            const double gz_r = (g[2] + (gh-gk)*prev_p)*rho*(1.0-rho);
            const double gz_e = (g[3] + (gk-gh)*prev_o)*eta*(1.0-eta);
            const double gs = beta_r*gz_r + beta_e*gz_e;
            double* dz = d_logits + 3*(offset+t);
            dz[0]=gz_q; dz[1]=gz_r; dz[2]=gz_e;
            d_params[0] -= prev_p*match*gz_q;
            d_params[1] += match*gz_r;
            d_params[2] += match*gz_e;
            d_params[3] += gs * st[D_S_LAMBDA];
            carry_p = gk*(1.0-rho) + gh*rho;
            carry_o = gk*eta + gh*(1.0-eta);
        }
        offset += n;
    }
}
"""


@lru_cache(maxsize=1)
def native_kernel():
    """Build a dependency-free shared library once per host/code version."""
    if sys.platform != "linux":
        return None
    import fcntl
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return None
    identity = hashlib.sha256(_SOURCE.encode()).hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / f"streaming-filter-{os.getuid()}-{identity}"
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
    for func, ptr_count in ((lib.filter_forward, 6), (lib.filter_backward, 6)):
        func.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * ptr_count
        func.restype = None
    return lib


@torch.no_grad()
def make_cosine(e):
    """Frozen per-trajectory FP32 cosine matrix on CPU; rows follow original step order."""
    if e.ndim != 2:
        raise ValueError("Expected a [steps, hidden] trajectory")
    unit = F.normalize(e.detach().float(), dim=-1)
    return (unit @ unit.T).to("cpu").contiguous().numpy()


def _array_ptr(x):
    return x.ctypes.data


def _pairs_to_cpu(logits, params):
    # One host transfer per batch, even on a GPU device.
    return torch.cat((logits.reshape(-1), params)).detach().to("cpu", torch.float64).numpy()


class _NativeFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, params, lengths, cosines):
        count = logits.shape[0]
        packed = _pairs_to_cpu(logits, params)
        values = np.ascontiguousarray(packed[:3*count].reshape(count, 3))
        scalars = np.ascontiguousarray(packed[3*count:])
        offsets = np.asarray(lengths, dtype=np.int64)
        bank = tuple(np.ascontiguousarray(x, dtype=np.float32) for x in cosines)
        pointers = np.array([x.ctypes.data for x in bank], dtype=np.uintp)
        state = np.empty((count, 8), dtype=np.float64)
        outputs = np.empty((count, 4), dtype=np.float64)
        native_kernel().filter_forward(len(offsets), *map(_array_ptr, (
            offsets, pointers, values, scalars, state, outputs)))
        ctx.saved_arrays = offsets, state, scalars
        ctx.device, ctx.dtype = logits.device, logits.dtype
        return torch.from_numpy(outputs).to(logits)

    @staticmethod
    def backward(ctx, upstream):
        offsets, state, scalars = ctx.saved_arrays
        grad = upstream.detach().to("cpu", torch.float64).contiguous().numpy()
        d_values = np.empty((grad.shape[0], 3), dtype=np.float64)
        d_scalars = np.zeros(4, dtype=np.float64)
        native_kernel().filter_backward(len(offsets), *map(_array_ptr, (
            offsets, state, scalars, grad, d_values, d_scalars)))
        packed = torch.from_numpy(np.concatenate([d_values.reshape(-1), d_scalars])).to(
            device=ctx.device, dtype=ctx.dtype)
        return packed[:-4].reshape(-1, 3), packed[-4:], None, None


def torch_reference(logits, scalars, cosine):
    """Simple autograd implementation on one trajectory for cross-checking."""
    alpha, beta_r, beta_e, lam = scalars.unbind()
    previous_p = previous_o = logits.new_zeros(())
    log_qs, outputs = [], []
    for t, (step, recovery, reentry) in enumerate(logits.unbind()):
        s = (torch.logsumexp(torch.stack(log_qs) + lam*cosine[t, :t], dim=0) / lam
             if t else logits.new_zeros(()))
        step = step - alpha*previous_p.detach()*s.detach()
        q = torch.sigmoid(step)
        log_qs.append(F.logsigmoid(step.detach()))
        rho, eta = torch.sigmoid(recovery+beta_r*s), torch.sigmoid(reentry+beta_e*s)
        transition_q = q.detach()
        kappa = previous_p*(1-rho) + previous_o*eta
        p = transition_q + (1-transition_q)*kappa
        o = (1-transition_q)*(previous_p*rho + previous_o*(1-eta))
        outputs.append(torch.stack((q, p, rho, eta)))
        previous_p, previous_o = p, o
    return torch.stack(outputs)


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta_rho = nn.Parameter(torch.zeros(()))
        self.beta_eta = nn.Parameter(torch.zeros(()))
        self.lambda_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))

    def forward_batch_events(self, e, lengths, cached_cosines=None):
        """Return q, marginal Prefix p, correction rho, and re-entry eta."""
        lengths = tuple(int(n) for n in lengths)
        if not lengths or min(lengths) <= 0 or sum(lengths) != e.shape[0]:
            raise ValueError("Expected one or more complete, nonempty trajectories")
        if cached_cosines is None:
            cached_cosines = tuple(make_cosine(part) for part in e.split(lengths))
        if len(cached_cosines) != len(lengths) or any(
            c.shape != (n, n) for c, n in zip(cached_cosines, lengths)
        ):
            raise ValueError("Cosines must match each complete trajectory")
        weights = torch.cat((self.step.weight, self.recovery.weight, self.reentry.weight))
        biases = torch.cat((self.step.bias, self.recovery.bias, self.reentry.bias))
        logits = F.linear(e, weights, biases)
        scalars = torch.stack((self.alpha, self.beta_rho, self.beta_eta, F.softplus(self.lambda_raw)))
        if native_kernel() is not None:
            return _NativeFilter.apply(logits, scalars, lengths, cached_cosines)
        # This fallback also keeps the source usable on machines without a C++ compiler.
        device, dtype = logits.device, logits.dtype
        cpu_logits, cpu_params = logits.to("cpu", torch.float64), scalars.to("cpu", torch.float64)
        result = [torch_reference(z, cpu_params, torch.as_tensor(c, device="cpu", dtype=torch.float64))
                  for z, c in zip(cpu_logits.split(lengths), cached_cosines)]
        return torch.cat(result).to(device=device, dtype=dtype)

    def forward_batch(self, e, lengths, cached_cosines=None):
        return self.forward_batch_events(e, lengths, cached_cosines)[:, :2]

    def forward_traj(self, e, cached_cosine=None):
        bank = None if cached_cosine is None else (cached_cosine,)
        return self.forward_batch(e, [len(e)], bank)

    forward = forward_traj


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction="sum") / targets.shape[0]


def event_risk_masks(y_step, y_prefix, lengths):
    """Use ordered retained labels, resetting history on every trajectory."""
    lengths = tuple(int(n) for n in lengths)
    if not lengths or min(lengths) <= 0 or sum(lengths) != y_step.numel():
        raise ValueError("Lengths must partition all retained steps into nonempty trajectories")
    if y_step.ndim != 1 or y_prefix.shape != y_step.shape:
        raise ValueError("Expected one Step and one Prefix label per retained position")
    starts = torch.as_tensor(np.cumsum((0,) + lengths[:-1]), device=y_step.device)
    ids = torch.arange(y_step.numel(), device=y_step.device)
    is_start = torch.zeros_like(y_step, dtype=torch.bool)
    is_start[starts] = True
    start_id = torch.where(is_start, ids, -1).cummax(0).values
    last_positive = torch.where(y_prefix == 1, ids, -1).cummax(0).values
    last_before = torch.cat((ids.new_full((1,), -1), last_positive[:-1]))
    eligible = (y_step == 0) & (last_before >= start_id)
    return eligible & (last_before == ids-1), eligible & (last_before < ids-1)


def event_supervised_loss(events, y_step, y_prefix, lengths):
    """Marginal Step/Prefix BCE plus one within-risk-set mean per transition."""
    if events.shape != (y_step.numel(), 4):
        raise ValueError("Expected [retained steps, 4] in q, p, rho, eta order")
    unresolved, recovered = event_risk_masks(y_step, y_prefix, lengths)
    target = y_prefix.to(events)
    correction = F.binary_cross_entropy(events[:, 2], 1-target, reduction="none")
    reentry = F.binary_cross_entropy(events[:, 3], target, reduction="none")
    return (marginal_bce(events[:, :2], y_step, y_prefix)
            + (correction * unresolved).sum() / unresolved.sum().clamp_min(1)
            + (reentry * recovered).sum() / recovered.sum().clamp_min(1))
