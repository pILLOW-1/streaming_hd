"""Supervised observations of a retained step relative to its predicted error history."""
import torch
from torch import nn
from torch.nn import functional as F


LANDMARKS = 128
SMALL = 15


class StateModel(nn.Module):
    def __init__(self, width=5120):
        super().__init__()
        self.width = width
        self.register_buffer("step_weight", torch.zeros(1, width))
        self.register_buffer("step_bias", torch.zeros(1))
        self.register_buffer("landmarks", torch.zeros(3, LANDMARKS, width))
        self.register_buffer("bandwidth", torch.ones(3))
        dim = 3 * LANDMARKS + SMALL
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.classifier = nn.Linear(dim, 2)

    def views(self, packed):
        """All rows belong to one causal trajectory of retained steps."""
        e, end, s, mask = packed.detach().split((self.width, self.width, 152, 8), dim=1)
        pool = F.normalize(e)
        endpoint = F.normalize(end)
        weight = F.linear(e, self.step_weight, self.step_bias).sigmoid().square()
        # Deterministic prefix sums on CPU and CUDA with strict torch settings.
        prefix = weight * pool
        offset = 1
        while offset < len(prefix):
            prefix = torch.cat((prefix[:offset], prefix[offset:] + prefix[:-offset]), dim=0)
            offset *= 2
        old = F.pad(prefix[:-1], (0, 0, 1, 0))
        old = F.normalize(old)
        previous = F.pad(pool[:-1], (0, 0, 1, 0))
        delta = F.normalize(pool - old)
        token = (s.reshape(-1, 8, 19)[:, :, :3] / 4).tanh()
        valid = mask.bool().unsqueeze(-1)
        token_mean = (token * valid).sum(1) / valid.sum(1).clamp_min(1)
        token_high = token.masked_fill(~valid, -torch.inf).amax(1)
        token_low = token.masked_fill(~valid, torch.inf).amin(1)
        small = torch.cat(((e.norm(dim=1,keepdim=True) + 1).log(),
                           (end.norm(dim=1,keepdim=True) + 1).log(),
                           (pool * endpoint).sum(1,keepdim=True),
                           (pool * old).sum(1,keepdim=True),
                           (endpoint * old).sum(1,keepdim=True),
                           (pool * previous).sum(1,keepdim=True),
                           token_mean, token_high, token_low), dim=1)
        return (pool, endpoint, delta), small

    def features(self, row):
        views, small = self.views(row)
        columns = []
        for i, view in enumerate(views):
            distance = (1 - view @ self.landmarks[i].T).clamp_min(0)
            columns.append(torch.exp(-distance / self.bandwidth[i]))
        return torch.cat([*columns, small], dim=1)

    def forward_batch_events(self, packed, lengths):
        rows = packed.split(tuple(map(int, lengths)), dim=0)
        features = torch.cat([self.features(row) for row in rows])
        scores = self.classifier((features - self.center) / self.scale).sigmoid()
        q, conditional = scores.unbind(dim=1)
        # No earlier retained step can contribute an inherited error at t=1.
        sizes = torch.as_tensor(lengths,device=q.device,dtype=torch.long)
        first = sizes.cumsum(0) - sizes
        conditional = conditional.index_fill(0, first, 0.)
        p = q + (1 - q) * conditional
        return torch.stack([q,p], dim=1)
