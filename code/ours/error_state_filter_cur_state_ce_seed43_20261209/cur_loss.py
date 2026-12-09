"""Step BCE and full-state CE on ordered, retained trajectories."""
import ctypes
import fcntl
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn import functional as F


def full_state_targets(prefix):
    prefix = np.asarray(prefix)
    if prefix.ndim != 1 or not len(prefix) or not np.isin(prefix, (0, 1)).all():
        raise ValueError("Expected binary Prefix targets for one retained trajectory")
    return np.where(prefix == 1, 1, 2 * np.maximum.accumulate(prefix)).astype(np.int64)


@lru_cache(maxsize=1)
def kernel():
    source = Path(__file__).with_suffix(".cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    build = Path(tempfile.gettempdir()) / f"cur-nll-{os.getuid()}-{digest}"
    build.mkdir(mode=0o700, exist_ok=True)
    library = build / "loss.so"
    with (build / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            pending = build / "building.so"
            subprocess.run(["c++", "-std=c++11", "-O3", "-shared", "-fPIC",
                            str(source), "-o", str(pending)], check=True)
            pending.replace(library)
    func = ctypes.CDLL(str(library)).state_nll
    func.restype = ctypes.c_double
    func.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    return func


class StateNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, lengths, labels):
        lengths = np.asarray(lengths, dtype=np.int64)
        z = logits.detach().to("cpu", torch.float64).contiguous().numpy()
        y = labels.detach().to("cpu", torch.int64).contiguous().numpy()
        if (z.shape != (len(y), 3) or y.ndim != 1 or lengths.ndim != 1 or not len(lengths)
                or lengths.min() < 1 or lengths.sum() != len(y) or y.min() < 0 or y.max() > 2):
            raise ValueError("Invalid batch for full-state CE")
        grad = np.empty_like(z)
        total = kernel()(len(lengths), lengths.ctypes.data, z.ctypes.data, y.ctypes.data, grad.ctypes.data)
        if not np.isfinite(total):
            raise FloatingPointError("Invalid state log probability")
        ctx.save_for_backward(torch.from_numpy(grad / len(y)).to(logits))
        return logits.new_tensor(total / len(y))

    @staticmethod
    def backward(ctx, upstream):
        return ctx.saved_tensors[0] * upstream, None, None


def training_loss(logits, lengths, step_y, states):
    return F.binary_cross_entropy_with_logits(logits[:, 0], step_y.to(logits)) + StateNLL.apply(logits, lengths, states)
