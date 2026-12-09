"""Memory-bounded FP32 computation on frozen BF16 inputs, with the original token MLP."""
import numpy as np
import torch
from torch.nn import functional as F
from learnable_pool import Detector as Base

TILE = 2048

class FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, weight, bias):
        ctx.save_for_backward(tokens)
        outputs = [F.linear(chunk.float(), weight, bias) for chunk in tokens.split(TILE)]
        return torch.cat(outputs, dim=0)

    @staticmethod
    def backward(ctx, grad):
        (tokens,) = ctx.saved_tensors
        dw = grad.new_zeros((grad.shape[1], tokens.shape[1]))
        for start in range(0, len(tokens), TILE):
            end = min(start + TILE, len(tokens))
            dw.addmm_(grad[start:end].T, tokens[start:end].float())
        return None, dw, grad.sum(0)

class FrozenPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, logits, sizes):
        ids = torch.arange(len(sizes), device=sizes.device).repeat_interleave(sizes, output_size=len(tokens))
        maximum = torch.segment_reduce(logits, 'max', lengths=sizes)
        unnorm = (logits - maximum[ids]).exp()
        weights = unnorm / torch.segment_reduce(unnorm, 'sum', lengths=sizes)[ids]
        # Column tiles preserve the original within-step addition order.
        pooled = logits.new_empty((len(sizes), tokens.shape[1]))
        for col in range(0, tokens.shape[1], 256):
            block = tokens[:,col:col+256].float() * weights[:, None]
            pooled[:,col:col+256] = torch.segment_reduce(block, 'sum', lengths=sizes)
        ctx.save_for_backward(tokens, weights, ids, pooled)
        return pooled

    @staticmethod
    def backward(ctx, grad):
        tokens, weights, ids, pooled = ctx.saved_tensors
        offset = (pooled * grad).sum(1)
        dl = weights.new_empty(len(tokens))
        for start in range(0, len(tokens), TILE):
            sl = slice(start, start+TILE)
            pos = ids[sl]
            dot = (tokens[sl].float() * grad[pos]).sum(1)
            dl[sl] = weights[sl] * (dot - offset[pos])
        return None, dl, None

class Detector(Base):
    def pool(self, tokens, lengths):
        x = FrozenProjection.apply(tokens, self.token_scorer[0].weight, self.token_scorer[0].bias)
        for module in list(self.token_scorer.children())[1:]:
            x = module(x)
        sizes = torch.tensor(lengths, device=x.device)
        return FrozenPool.apply(tokens, x.flatten(), sizes)

def scores(model, rows, indices):
    chosen = [rows[i] for i in indices]
    lengths = [n for _, sizes in chosen for n in sizes]
    bits = np.concatenate([row[0] for row in chosen], axis=0)
    tokens = torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    return model.forward_batch_events(model.pool(tokens, lengths), [len(sizes) for _, sizes in chosen])
