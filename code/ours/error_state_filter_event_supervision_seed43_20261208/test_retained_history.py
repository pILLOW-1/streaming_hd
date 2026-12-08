"""Synthetic CPU regression for the same step selection and recurrence used in fitting."""
import unittest

import numpy as np
import torch

from retained_history import scores, select_retained, trajectory
from state_model import StateModel, event_supervised_loss


def check_forward_and_gradients(device):
    torch.manual_seed(42)
    rng = np.random.default_rng(43)
    full = [rng.normal(size=(length, 8)).astype(np.float32) for length in (6, 4, 2)]
    # Includes leading, internal and trailing gaps, a singleton and a fully kept trajectory.
    kept = [[1, 3, 4], [2], [0, 1]]
    net = StateModel(8).to(device)
    with torch.no_grad():
        net.alpha.fill_(0.8)
        net.beta_rho.fill_(0.6)
        net.beta_eta.fill_(-0.7)
    order = [1, 0, 2]

    def predict(originals):
        rows = [trajectory(select_retained(x, ids), device) for x, ids in zip(originals, kept)]
        for (e, cosine), ids in zip(rows, kept):
            assert len(e) == len(ids) and cosine.shape == (len(ids), len(ids))
        return scores(net, rows, order)

    reference = []
    for i in order:
        e = torch.from_numpy(full[i][kept[i]]).to(device)
        reference.append(net.forward_batch_events(e, [len(e)]))

    actual = predict(full)
    changed = [x.copy() for x in full]
    for x, ids in zip(changed, kept):
        omitted = np.ones(len(x), dtype=bool)
        omitted[ids] = False
        x[omitted] = np.nan
    predictions = [actual, predict(changed), torch.cat(reference)]
    y = torch.tensor([1, 0, 0, 1, 1, 0], device=device)
    c = torch.tensor([1, 0, 1, 1, 1, 1], device=device)
    lengths = [len(kept[i]) for i in order]
    losses = [event_supervised_loss(events, y, c, lengths) for events in predictions]
    gradients = [torch.autograd.grad(loss, tuple(net.parameters())) for loss in losses]
    for i in (1, 2):
        torch.testing.assert_close(predictions[i], actual, rtol=2e-5, atol=3e-6)
        torch.testing.assert_close(losses[i], losses[0], rtol=2e-5, atol=3e-6)
        for ga, gb in zip(gradients[0], gradients[i]):
            torch.testing.assert_close(gb, ga, rtol=4e-4, atol=2e-5)


class TestRetainedHistory(unittest.TestCase):
    def test_predictions_and_gradients(self):
        check_forward_and_gradients('cpu')

    def test_raw_spans_use_original_ids(self):
        spans = [(10, 12), (12, 15), (15, 20), (20, 21)]
        self.assertEqual(select_retained(spans, [0, 2]), [(10, 12), (15, 20)])
        for bad in ([], [1, 1], [2, 0], [-1, 2], [0, 4], [0., 2.]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_retained(spans, bad)


if __name__ == '__main__':
    unittest.main()
