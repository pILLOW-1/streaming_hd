"""Addressed delta memories on the original current-step error-state filter."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def delta_step(logits, key, state, gamma_q, lambda_rho, lambda_eta):
    p, omega, unresolved, recovered = state
    m_read = (key * unresolved).sum(-1)
    n_read = (key * recovered).sum(-1)
    a = (m_read.square() / (unresolved.square().sum(-1) + 1e-8)).clamp_max(1)
    b = (n_read.square() / (recovered.square().sum(-1) + 1e-8)).clamp_max(1)
    step_logit, recovery_logit, reentry_logit = logits.unbind(-1)
    q = (step_logit + gamma_q * a).sigmoid()
    rho = recovery_logit.sigmoid() * (1 - lambda_rho * (1 - a))
    eta = reentry_logit.sigmoid() * (1 - lambda_eta * (1 - b))
    gate = q.detach()
    keep = 1 - gate
    next_p = (gate + keep * (p * (1 - rho) + omega * eta)).clamp_max(1)
    next_omega = keep * (p * rho + omega * (1 - eta))
    transfer = keep * (rho * m_read - eta * n_read)
    next_m = unresolved + key * (gate * (1 - m_read) - transfer).unsqueeze(-1)
    next_n = recovered + key * transfer.unsqueeze(-1)
    return torch.stack((q, next_p, rho, eta), -1), (next_p, next_omega, next_m, next_n)


class StateModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.step = nn.Linear(width, 1)
        self.recovery = nn.Linear(width, 1)
        self.reentry = nn.Linear(width, 1)
        self.projection = nn.Linear(width, 32, bias=False)
        self.gamma_q = nn.Parameter(torch.zeros(()))
        self.theta_rho = nn.Parameter(torch.tensor(-4.))
        self.theta_eta = nn.Parameter(torch.tensor(-4.))
        self.register_buffer('mu', torch.zeros(width))
        self.register_buffer('sigma', torch.ones(width))

    @torch.no_grad()
    def fit_train_statistics(self, rows):
        total = torch.zeros_like(self.mu, dtype=torch.float64)
        squared = torch.zeros_like(total)
        count = 0
        for row in rows:
            x = row.to(total)
            total += x.sum(0)
            squared += x.square().sum(0)
            count += len(x)
        if not count:
            raise ValueError('TRAIN must contain retained steps')
        mean = total / count
        self.mu.copy_(mean)
        self.sigma.copy_((squared / count - mean.square()).clamp_min(0).sqrt().clamp_min(1e-6))

    @property
    def lambda_rho(self):
        return self.theta_rho.sigmoid()

    @property
    def lambda_eta(self):
        return self.theta_eta.sigmoid()

    def make_optimizer(self, lr, weight_decay):
        gates = [self.theta_rho, self.theta_eta, self.gamma_q]
        ids = {id(v) for v in gates}
        regular = [v for v in self.parameters() if id(v) not in ids]
        return torch.optim.Adam([dict(params=regular,weight_decay=weight_decay),
                                 dict(params=gates,weight_decay=0.)],lr=lr)

    def forward_batch_events(self, e, lengths, cached_cosines=None, diagnostics=False):
        lengths = tuple(map(int, lengths))
        if cached_cosines is not None or e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
            raise ValueError('Expected complete retained trajectories and their step features')
        keys = F.normalize(self.projection((e - self.mu) / self.sigma), dim=-1, eps=1e-8)
        heads = (self.step, self.recovery, self.reentry)
        logits = F.linear(e, torch.cat([h.weight for h in heads]), torch.cat([h.bias for h in heads]))
        if e.is_cuda and e.dtype == torch.float32:
            from itertools import accumulate
            from kernels import DeltaScan
            offsets = torch.tensor([0, *accumulate(lengths)], device=e.device, dtype=torch.int32)
            gates = torch.stack((self.gamma_q, self.lambda_rho, self.lambda_eta))
            if diagnostics:
                if torch.is_grad_enabled():
                    raise RuntimeError("Diagnostics require inference mode")
                from kernels import diagnostic_events
                return diagnostic_events(logits.contiguous(),keys.contiguous(),offsets,gates)
            return DeltaScan.apply(logits.contiguous(), keys.contiguous(), offsets, gates)
        frames = pad_sequence(torch.cat((logits, keys), -1).split(lengths))
        scalar = e.new_zeros(len(lengths))
        memory = e.new_zeros(len(lengths), keys.size(-1))
        state = (scalar, scalar, memory, memory)
        outputs = []
        for frame in frames.unbind():
            previous_m = state[2]
            events, state = delta_step(frame[:, :3], frame[:, 3:], state,
                                       self.gamma_q, self.lambda_rho, self.lambda_eta)
            if diagnostics:
                k = frame[:, 3:]
                overlap = ((k*previous_m).sum(-1).square() / (previous_m.square().sum(-1)+1e-8)).clamp_max(1)
                events = torch.cat((events,overlap[:,None],frame[:,1:2].sigmoid()),dim=-1)
            outputs.append(events)
        events = torch.stack(outputs, dim=1)
        return torch.cat([row[:n] for row, n in zip(events, lengths)])

    def forward_batch(self, e, lengths):
        return self.forward_batch_events(e, lengths)[:, :2]

    def forward(self, e):
        return self.forward_batch(e, [len(e)])

    forward_traj = forward


def marginal_bce(probabilities, y_step, y_prefix):
    targets = torch.stack((y_step, y_prefix), dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities, targets, reduction='sum') / len(targets)
