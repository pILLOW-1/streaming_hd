"""TRAIN-only surrogate for Prefix A_post on whole-trajectory batches."""
import numpy as np
import torch
from torch.nn import functional as F


def earlier_prefix(records):
    flags = []
    for row in records:
        labels = np.asarray(row['prefix_hallucination'], dtype=bool)
        if len(labels) != len(row['retained_original_step_ids']) or not len(labels):
            raise ValueError('Expected aligned nonempty retained Prefix labels')
        flags.append(np.r_[False, np.logical_or.accumulate(labels)[:-1]])
    return np.concatenate(flags)


def post_rank_loss(prefix_probability, labels, earlier):
    scores = torch.logit(prefix_probability, eps=1e-7)
    positive = scores[labels == 1]
    recovered = scores[(labels == 0) & earlier]
    if not positive.numel() or not recovered.numel():
        return scores.sum() * 0.
    return F.softplus(recovered[:, None] - positive[None, :]).mean()


def check_ranking(device):
    records = [dict(prefix_hallucination=[0, 1, 0, 1], retained_original_step_ids=[0, 3, 4, 6]),
               dict(prefix_hallucination=[0, 1, 0], retained_original_step_ids=[1, 3, 4])]
    prior = torch.tensor(earlier_prefix(records), device=device)
    assert prior.tolist() == [False, False, True, True, False, False, True]
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0], device=device)
    p = torch.tensor([.8, .4, .7, .9, .1, .6, .3], device=device, dtype=torch.float64, requires_grad=True)
    actual = post_rank_loss(p, y, prior)
    logits = torch.logit(p)
    expected = torch.stack([F.softplus(logits[j]-logits[i]) for i in (1, 3, 5) for j in (2, 6)]).mean()
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual, p)
    assert (grad[[1, 3, 5]] < 0).all() and (grad[[2, 6]] > 0).all() and (grad[[0, 4]] == 0).all()
    for mask in (y == 0, y == 1):
        empty = post_rank_loss(p[mask], y[mask], prior[mask])
        assert empty.item() == 0. and torch.autograd.grad(empty, p)[0].abs().sum().item() == 0.
