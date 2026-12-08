"""Current-step error filter with additive, causal, pooled-step relation readouts.

Stage the original current-step state_model.py alongside this module. Input e is
the frozen step_exp3 pool of each *retained* step, in trajectory order. This arm
does not consume individual token states or identify supervised error origins.
"""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from state_model import StateModel as CurrentStepModel
from state_model import _NativeFilter, marginal_bce, native_kernel, torch_filter


class RelationReadout(nn.Module):
    """Read all earlier candidate steps using a normalized positive rank-r kernel."""

    def __init__(self, width, rank, outputs):
        super().__init__()
        self.rank = rank
        self.project = nn.Linear(width, 2 * rank, bias=False)
        self.readout = nn.Linear(3 * rank, outputs, bias=False)
        nn.init.zeros_(self.readout.weight)

    def project_steps(self, e):
        projection = self.project(e)
        if projection.dtype in (torch.float16, torch.bfloat16):
            projection = projection.float()
        q_raw, k_raw = projection.chunk(2, dim=-1)
        query = (sqrt(self.rank) * F.normalize(q_raw, dim=-1)).softmax(-1)
        key = (sqrt(self.rank) * F.normalize(k_raw, dim=-1)).softmax(-1)
        value = k_raw.tanh()
        return query, key, value

    def features(self, e, lengths, confidence):
        query, key, value = self.project_steps(e)
        confidence = confidence.detach().to(value)
        # Kernel weight for historical step j equals c_j * dot(query_t, key_j).
        # Retrieve the weighted mean of [c_j, c_j * value_j]. Repeating every
        # past candidate the same number of times leaves this readout unchanged.
        historical_value = torch.cat(
            (torch.ones_like(confidence), confidence, confidence * value), dim=-1
        )
        updates = (confidence * key).unsqueeze(-1) * historical_value.unsqueeze(1)
        segments = []
        for segment in updates.split(lengths):
            # Exclusive prefix, restarted before each complete retained trajectory.
            # CUDA floating cumsum is unavailable under the reference worker's
            # strict deterministic mode in some supported PyTorch releases.
            prefix = segment[:-1]
            if prefix.is_cuda:
                stride = 1
                while stride < len(prefix):
                    prefix = torch.cat((prefix[:stride], prefix[stride:] + prefix[:-stride]))
                    stride *= 2
            else:
                prefix = prefix.cumsum(0)
            segments.append(torch.cat((torch.zeros_like(segment[:1]), prefix)))
        history = torch.cat(segments)
        matched = torch.bmm(query.unsqueeze(1), history).squeeze(1)
        raw_denominator = matched[:, :1]
        denominator = torch.where(raw_denominator > 0, raw_denominator, torch.ones_like(raw_denominator))
        mass = matched[:, 1:2] / denominator
        content = matched[:, 2:] / denominator
        # Current-versus-retrieved difference and agreement both vanish for
        # empty history. The relation is directed: q_t and k_j use different maps.
        return torch.cat((content, mass * value - content, value * content), dim=-1)

    def forward(self, e, lengths, confidence):
        return self.readout(self.features(e, lengths, confidence).to(self.readout.weight.dtype))


class StateModel(CurrentStepModel):
    """Drop-in model for the original worker's retained_history.scores interface."""

    def __init__(self, width, rank=8):
        super().__init__(width)
        if not isinstance(rank, int) or rank < 1:
            raise ValueError("Positive integer relation rank required")
        self.step_relation = RelationReadout(width, rank, 1)
        self.prefix_relation = RelationReadout(width, rank, 2)

    def event_logits(self, e, lengths):
        e = e.detach()
        weights = torch.cat((self.step.weight, self.recovery.weight, self.reentry.weight))
        biases = torch.cat((self.step.bias, self.recovery.bias, self.reentry.bias))
        base = F.linear(e, weights, biases)
        # A frozen-in-backprop local Step proposal is available for all j in
        # parallel; it is the uncorrected Step logit, not the final Step output.
        confidence = base[:, :1].detach().sigmoid()
        delta_step = self.step_relation(e, lengths, confidence)
        delta_events = self.prefix_relation(e, lengths, confidence)
        return base + torch.cat((delta_step, delta_events), dim=-1)

    def forward_batch_events(self, e, lengths, cached_cosines=None):
        if cached_cosines is not None:
            raise ValueError("The relation arm computes its own positive kernel")
        lengths = tuple(int(n) for n in lengths)
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError("Supply one or more complete, nonempty retained trajectories")
        logits = self.event_logits(e, lengths)
        if native_kernel() is not None:
            return _NativeFilter.apply(logits, lengths)
        return torch_filter(logits.to("cpu", torch.float64), lengths).to(logits)
