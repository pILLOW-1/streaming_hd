"""Regression tests for filtering an original trajectory before the detector."""
import unittest

import numpy as np
import torch

from retained_history import scores, select_retained, trajectory
from state_model import StateModel, marginal_bce


def check_forward_and_gradients(device):
    torch.manual_seed(42)
    rng = np.random.default_rng(43)
    full = [rng.normal(size=(n,8)).astype(np.float32) for n in (6,4,2)]
    kept = [[1,3,4], [2], [0,1]]
    order = [1,0,2]
    model = StateModel(8).to(device)

    def predict(originals):
        rows = [trajectory(select_retained(x,ids), device) for x,ids in zip(originals,kept)]
        assert all(row.shape == (len(ids),8) for row,ids in zip(rows,kept))
        return model.forward_batch_events(torch.cat([rows[i] for i in order]),[len(rows[i]) for i in order],teacher=rows[0].new_zeros((6,2)))

    altered = [x.copy() for x in full]
    for x, ids in zip(altered, kept):
        omitted = np.ones(len(x), dtype=bool)
        omitted[ids] = False
        x[omitted] = np.nan
    expected_rows = [torch.from_numpy(full[i][kept[i]]).to(device) for i in order]
    separate = torch.cat([model.forward_batch_events(e,[len(e)],teacher=e.new_zeros((len(e),2))) for e in expected_rows])
    predictions = [predict(full),predict(altered),separate]
    ys = torch.tensor([1,0,0,1,1,0],device=device)
    yp = torch.tensor([1,0,1,1,1,1],device=device)
    losses = [marginal_bce(events[:,:2],ys,yp) for events in predictions]
    gradients = [torch.autograd.grad(loss,tuple(model.parameters())) for loss in losses]
    for i in (1,2):
        torch.testing.assert_close(predictions[i],predictions[0],rtol=2e-5,atol=3e-6)
        torch.testing.assert_close(losses[i],losses[0],rtol=2e-5,atol=3e-6)
        for actual, expected in zip(gradients[i],gradients[0]):
            torch.testing.assert_close(actual,expected,rtol=4e-4,atol=2e-5)


class TestRetainedHistory(unittest.TestCase):
    def test_predictions_and_gradients(self):
        check_forward_and_gradients("cpu")

    def test_original_step_indices(self):
        spans = [(10,12),(12,15),(15,20),(20,21)]
        self.assertEqual(select_retained(spans,[0,2]),[(10,12),(15,20)])
        for bad in ([],[1,1],[2,0],[-1,2],[0,4],[0.,2.]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_retained(spans,bad)


if __name__ == "__main__":
    unittest.main()
