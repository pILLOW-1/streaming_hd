"""Shared step-local token scorer and whole-trajectory state scan."""
import torch
from legacy_scorer import scorer
from state_model import StateModel

class Detector(StateModel):
    def __init__(self, width):
        super().__init__(width)
        self.token_scorer = scorer(width)

    def pool(self, tokens, token_lengths):
        # One scorer evaluation gives one BN update for the complete training batch.
        logits = self.token_scorer(tokens).flatten()
        sizes = torch.tensor(token_lengths, device=logits.device)
        peaks = torch.segment_reduce(logits.detach(), "max", lengths=sizes)
        weights = (logits - peaks.repeat_interleave(sizes, output_size=len(tokens))).exp()
        denom = torch.segment_reduce(weights, "sum", lengths=sizes)
        weights = weights / denom.repeat_interleave(sizes, output_size=len(tokens))
        return torch.segment_reduce(tokens * weights[:, None], "sum", lengths=sizes)

def scores(model, rows, indices):
    import numpy as np
    chosen = [rows[i] for i in indices]
    bit_arrays = [item[0] for item in chosen]
    token_lengths = [n for _, sizes in chosen for n in sizes]
    packed = np.concatenate(bit_arrays, axis=0).view(np.int16)
    device = model.step.weight.device
    tokens = torch.from_numpy(packed).to(device=device).view(torch.bfloat16).float()
    pooled = model.pool(tokens, token_lengths)
    return model.forward_batch_events(pooled, [len(sizes) for _, sizes in chosen])
