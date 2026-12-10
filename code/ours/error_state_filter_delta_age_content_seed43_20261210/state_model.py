"""Causal error-state filter with state-conditional content and expected spell age."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class Memory(NamedTuple):
    p: torch.Tensor
    omega: torch.Tensor
    m: torch.Tensor
    n: torch.Tensor
    age: torch.Tensor
    recovered_age: torch.Tensor


def log_age_basis(age):
    """Linear interpolation at ages 0, 1, 3, 7, 15, constant above 15."""
    position = torch.log2(1 + age).clamp(0, 4).unsqueeze(-1)
    knots = torch.arange(5, device=age.device, dtype=age.dtype)
    return (1 - (position - knots).abs()).clamp_min(0)


def relation_features(key, memory):
    direction = F.normalize(memory, dim=-1, eps=1e-8)
    features = torch.cat((direction, key * direction, (key - direction).abs()), dim=-1)
    return torch.where(memory.norm(dim=-1, keepdim=True) > 1e-8, features, 0)


def advance_memory(previous, key, new, stay_u, reenter, repair, stay_r):
    """Posterior means in each state. An entry starts a fresh spell at age zero."""
    p = new + stay_u + reenter
    omega = repair + stay_r
    # Empty states have zero conditional moments. No epsilon bias for small nonzero masses.
    p_den = torch.where(p > 0, p, 1)
    omega_den = torch.where(omega > 0, omega, 1)
    m = ((new / p_den).unsqueeze(-1) * key
         + (stay_u / p_den).unsqueeze(-1) * previous.m
         + (reenter / p_den).unsqueeze(-1) * previous.n)
    n = ((repair / omega_den).unsqueeze(-1) * previous.m
         + (stay_r / omega_den).unsqueeze(-1) * previous.n)
    age = (stay_u / p_den) * (previous.age + 1)
    recovered_age = (stay_r / omega_den) * (previous.recovered_age + 1)
    return Memory(p.clamp_max(1), omega.clamp_max(1), m, n, age, recovered_age)


def write_observed(previous, key, targets):
    """Write the observed transition after scoring. Only the TRAIN writer calls this."""
    new, unresolved = targets.unbind(-1)
    recovered = (1 - unresolved) * (previous.p + previous.omega)
    stay_u = (1 - new) * unresolved * previous.p
    reenter = (1 - new) * unresolved * previous.omega
    repair = (1 - unresolved) * previous.p
    stay_r = (1 - unresolved) * previous.omega
    # An observed unresolved prefix can have an origin outside the retained steps.
    # Mark it unresolved, but leave content zero until there is attributable content.
    m = new[:, None] * key + stay_u[:, None] * previous.m + reenter[:, None] * previous.n
    n = repair[:, None] * previous.m + stay_r[:, None] * previous.n
    return Memory(unresolved, recovered, m, n, stay_u * (previous.age + 1),
                  stay_r * (previous.recovered_age + 1))


def _previous(values, initial):
    """Flat one-position shift. Callers mask trajectory boundaries."""
    return torch.cat((values.new_full((1,), initial), values[:-1]))


def _observed_history(keys, targets, lengths):
    """Build the memory read at every retained step before that step's gold write."""
    index = torch.arange(len(targets), device=targets.device)
    sizes = torch.as_tensor(lengths, device=targets.device)
    first = torch.repeat_interleave(sizes.cumsum(0) - sizes, sizes, output_size=len(targets))
    at_start = index == first
    new, unresolved = targets.bool().unbind(1)
    prev_u = _previous(unresolved, False) & ~at_start
    prev_positive = _previous(torch.where(unresolved, index, -1).cummax(0).values, -1)
    prev_r = (prev_positive >= first) & ~prev_u

    # A new error overwrites content while correction and reentry move that same key.
    source = _previous(torch.where(new, index, -1).cummax(0).values, -1)
    old_key = keys.index_select(0, source.clamp_min(0))
    m = torch.where(((source >= first) & prev_u)[:, None], old_key, 0)
    n = torch.where(((source >= first) & prev_r)[:, None], old_key, 0)
    starts_spell = at_start | new | (unresolved != prev_u)
    entered = _previous(torch.where(starts_spell, index, -1).cummax(0).values, -1)
    age = (index - 1 - entered).to(targets.dtype)
    return Memory(prev_u.to(targets), prev_r.to(targets), m, n,
                  torch.where(prev_u, age, 0), torch.where(prev_r, age, 0))


def _predicted_prefix(q, rho, eta, lengths):
    """Parallel affine scan of predicted masses; gold labels never enter this scan."""
    padded = pad_sequence(torch.stack((q.detach(), rho, eta), dim=-1).split(lengths), batch_first=True)
    g, correction, reentry = padded.unbind(-1)
    # p+w = 1 - product(1-q). Substitute w_(t-1) to get p_t = b + a*p_(t-1).
    log_clean = torch.log1p(-g).cumsum(1)
    prev_ever = -torch.expm1(F.pad(log_clean[:, :-1], (1, 0)))
    b = g + (1 - g) * reentry * prev_ever
    a = (1 - g) * (1 - correction - reentry)
    stride = 1
    while stride < a.size(1):
        b = torch.cat((b[:, :stride], b[:, stride:] + a[:, stride:] * b[:, :-stride]), dim=1)
        a = torch.cat((a[:, :stride], a[:, stride:] * a[:, :-stride]), dim=1)
        stride *= 2
    return torch.cat([row[:n] for row, n in zip(b.clamp(0, 1), lengths)])


class StateModel(nn.Module):
    """All features are ordered retained steps; callers fit preprocessor statistics on TRAIN."""

    def __init__(self, width, variant='both'):
        super().__init__()
        if variant not in ('control', 'age', 'content', 'both'):
            raise ValueError(f'Unknown memory variant: {variant}')
        self.variant = variant
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        self.use_age = variant in ('age', 'both')
        self.use_content = variant in ('content', 'both')
        if self.use_content:
            self.projection = nn.Linear(width, 32, bias=False)
            self.relation_rho = nn.Parameter(torch.zeros(96))
            self.relation_eta = nn.Parameter(torch.zeros(96))
        if self.use_age:
            self.age_rho = nn.Parameter(torch.zeros(5))
            self.age_eta = nn.Parameter(torch.zeros(5))
        self.register_buffer('mu', torch.zeros(width))
        self.register_buffer('sigma', torch.ones(width))

    @torch.no_grad()
    def fit_train_statistics(self, rows):
        total = torch.zeros_like(self.mu, dtype=torch.float64)
        squared = torch.zeros_like(total)
        count = 0
        for row in rows:
            values = row.to(total)
            total += values.sum(0)
            squared += values.square().sum(0)
            count += len(values)
        if count == 0:
            raise ValueError('TRAIN must contain retained steps')
        mean = total / count
        self.mu.copy_(mean)
        self.sigma.copy_((squared / count - mean.square()).clamp_min(0).sqrt().clamp_min(1e-6))

    def make_optimizer(self, lr=1e-3, weight_decay=1e-2):
        heads = [param for head in (self.step, self.recovery, self.reentry)
                 for param in head.parameters()]
        head_ids = {id(param) for param in heads}
        extra = [param for param in self.parameters() if id(param) not in head_ids]
        groups = [dict(params=heads, lr=lr, weight_decay=weight_decay)]
        if extra:
            groups.append(dict(params=extra, lr=1e-2, weight_decay=0.0))
        return torch.optim.Adam(groups)

    def _events(self, logits, key, memory):
        step, recovery, reentry = logits.unbind(-1)
        rho_read = torch.zeros_like(step)
        eta_read = torch.zeros_like(step)
        if self.use_age:
            rho_read = log_age_basis(memory.age) @ self.age_rho
            eta_read = log_age_basis(memory.recovered_age) @ self.age_eta
        if self.use_content:
            rho_read = rho_read + relation_features(key, memory.m) @ self.relation_rho
            eta_read = eta_read + relation_features(key, memory.n) @ self.relation_eta
        rho = (recovery + torch.where(memory.p > 0, rho_read, 0)).sigmoid()
        eta = (reentry + torch.where(memory.omega > 0, eta_read, 0)).sigmoid()
        return step.sigmoid(), rho, eta

    def forward_padded(self, e, lengths, diagnostics=False):
        """Roll out B,T,D features. Events are q,p,rho,eta, zero on right padding.

        Diagnostics append previous U age, R age, p, omega, and raw rho and eta.
        """
        return self._rollout(e, lengths, diagnostics)

    def _rollout(self, e, lengths, diagnostics, observed_after_scoring=None):
        if e.ndim != 3 or e.size(-1) != self.step.in_features:
            raise ValueError('Expected a B,T,D tensor of retained features')
        lengths = tuple(map(int, lengths))
        if len(lengths) != e.size(0) or not lengths or min(lengths) < 1 or max(lengths) > e.size(1):
            raise ValueError('Invalid retained trajectory lengths')
        valid = torch.arange(e.size(1), device=e.device) < torch.tensor(lengths, device=e.device)[:, None]
        e = torch.where(valid.unsqueeze(-1), e, 0)
        logits = torch.cat((self.step(e), self.recovery(e), self.reentry(e)), dim=-1)
        if self.use_content:
            keys = F.normalize(self.projection((e - self.mu) / self.sigma), dim=-1, eps=1e-8)
        else:
            keys = e.new_empty((*e.shape[:2], 0))
        scalar = e.new_zeros(len(lengths))
        content = e.new_zeros(len(lengths), keys.size(-1))
        memory = Memory(scalar, scalar, content, content, scalar, scalar)
        predicted_p, predicted_w = scalar, scalar
        frames = []
        for t in range(e.size(1)):
            key = keys[:, t]
            q, rho, eta = self._events(logits[:, t], key, memory)
            new = q.detach()
            u = (1 - new) * predicted_p
            r = (1 - new) * predicted_w
            stay_u, reenter, repair, stay_r = u * (1 - rho), r * eta, u * rho, r * (1 - eta)
            if observed_after_scoring is None:
                next_memory = advance_memory(memory, key, new, stay_u, reenter, repair, stay_r)
                predicted_p, predicted_w = next_memory.p, next_memory.omega
            else:
                # The scored Prefix and its BPTT history always use predicted masses.
                predicted_p = (new + stay_u + reenter).clamp_max(1)
                predicted_w = (repair + stay_r).clamp_max(1)
                next_memory = write_observed(memory, key, observed_after_scoring[:, t])
            events = [q, predicted_p, rho, eta]
            if diagnostics:
                events.extend((memory.age, memory.recovered_age, memory.p, memory.omega,
                               logits[:, t, 1].sigmoid(), logits[:, t, 2].sigmoid()))
            frames.append(torch.stack(events, dim=-1))
            memory = next_memory
        return torch.where(valid.unsqueeze(-1), torch.stack(frames, dim=1), 0)

    def forward_batch_events(self, e, lengths, diagnostics=False):
        lengths = tuple(map(int, lengths))
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError('Expected complete retained trajectories and their step features')
        padded = pad_sequence(e.split(lengths), batch_first=True)
        events = self.forward_padded(padded, lengths, diagnostics)
        return torch.cat([row[:n] for row, n in zip(events, lengths)])

    def training_batch_events(self, e, lengths, targets, diagnostics=False):
        """Use earlier retained gold writes on TRAIN. Evaluation has a label-free API."""
        if not self.training:
            raise RuntimeError('Historical gold writes are available on TRAIN only')
        lengths = tuple(map(int, lengths))
        if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError('Expected complete retained trajectories')
        if targets.shape != (len(e), 2):
            raise ValueError('Expected aligned Step and Prefix targets')
        targets = targets.detach().to(e)
        if not torch.all(((targets == 0) | (targets == 1))) or torch.any(targets[:, 0] > targets[:, 1]):
            raise ValueError('Expected binary labels with Step <= Prefix')
        logits = torch.cat((self.step(e), self.recovery(e), self.reentry(e)), dim=1)
        keys = (F.normalize(self.projection((e - self.mu) / self.sigma), dim=-1, eps=1e-8)
                if self.use_content else e.new_empty((len(e), 0)))
        memory = _observed_history(keys, targets, lengths)
        q, rho, eta = self._events(logits, keys, memory)
        events = [q, _predicted_prefix(q, rho, eta, lengths), rho, eta]
        if diagnostics:
            events.extend((memory.age, memory.recovered_age, memory.p, memory.omega,
                           logits[:, 1].sigmoid(), logits[:, 2].sigmoid()))
        return torch.stack(events, dim=1)

    def forward_batch(self, e, lengths):
        return self.forward_batch_events(e, lengths)[:, :2]

    def forward(self, e):
        return self.forward_batch(e, [len(e)])

    forward_traj = forward


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction='sum') / len(targets)
