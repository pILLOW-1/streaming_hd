"""Build each trajectory from labeled original steps before any detector operation."""

import numpy as np
import torch


from state_model import make_cosine


def select_retained(original, original_ids):
    ids = np.asarray(original_ids)
    if (ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu"
            or ids[0] < 0 or ids[-1] >= len(original) or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Expected nonempty, strictly increasing original step IDs in bounds")
    if isinstance(original, np.ndarray):
        return original[ids]
    return [original[i] for i in ids]


def trajectory(pooled, device):
    """The loader supplies exactly one pooled row for each retained original ID."""
    e = torch.from_numpy(pooled).to(device=device)
    return e, make_cosine(e)


def scores(model, rows, indices):
    chosen = [rows[i] for i in indices]
    features = torch.cat([e for e, _ in chosen])
    lengths = [len(e) for e, _ in chosen]
    cosines = [cosine for _, cosine in chosen]
    return model.forward_batch_events(features, lengths, cosines)
