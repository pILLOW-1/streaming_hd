"""Select retained original steps before detector pooling and recurrence."""
import numpy as np
import torch


def select_retained(original, original_ids):
    ids = np.asarray(original_ids)
    if (ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu"
            or ids[0] < 0 or ids[-1] >= len(original) or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Expected nonempty, strictly increasing original step IDs in bounds")
    if isinstance(original, np.ndarray):
        return original[ids]
    return [original[i] for i in ids]


def trajectory(pooled, device):
    """The loader supplies one frozen pooled row per retained step."""
    return torch.from_numpy(pooled).to(device=device)


def scores(model, rows, indices):
    chosen = [rows[i] for i in indices]
    return model.forward_batch_events(torch.cat(chosen), [len(row) for row in chosen])

def last_token_indices(spans, origin):
    if any(start < origin or end <= start for start, end in spans):
        raise ValueError("Expected nonempty half-open reasoning-step spans")
    return np.asarray([end - 1 - origin for start, end in spans], dtype=np.int64)
