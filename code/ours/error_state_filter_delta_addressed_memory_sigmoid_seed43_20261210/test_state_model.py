import unittest
import torch
from state_model import StateModel, delta_step


class DeltaMemoryTests(unittest.TestCase):
    def test_initial_sigmoid_gates(self):
        torch.manual_seed(43)
        x = torch.randn(17, 12, dtype=torch.double)
        model = StateModel(12).double()
        model.fit_train_statistics([x[:7], x[7:]])
        torch.testing.assert_close(model.mu, x.mean(0))
        torch.testing.assert_close(model.sigma, x.std(0, unbiased=False))
        q, rho, eta = [head(x).sigmoid().flatten() for head in (model.step, model.recovery, model.reentry)]
        expected = []
        for indexes in (range(7), range(7, 17)):
            p = omega = 0.
            for i in indexes:
                p, omega = (q[i] + (1-q[i]) * (p*(1-rho[i])+omega*eta[i]),
                            (1-q[i]) * (p*rho[i]+omega*(1-eta[i])))
                expected.append(torch.stack([q[i], p, rho[i], eta[i]]))
        events = model.forward_batch_events(x,[7,10])
        torch.testing.assert_close(events[:,0],q)
        gate = torch.sigmoid(x.new_tensor(-4.))
        torch.testing.assert_close(model.lambda_rho,gate)
        torch.testing.assert_close(events[0,2],rho[0]*(1-gate))
        loss = events[:,1].sum()
        grad = torch.autograd.grad(loss,model.projection.weight)[0]
        self.assertGreater(grad.norm().item(),0)

    def test_selective_correction_and_reentry(self):
        key = torch.tensor([[1., 0.]])
        p = torch.tensor([1.])
        state = (p, 1-p, torch.ones_like(key), torch.zeros_like(key))
        _, corrected = delta_step(torch.tensor([[-100., 100., -100.]]), key, state, 0., 0., 0.)
        torch.testing.assert_close(corrected[2], torch.tensor([[0., 1.]]))
        torch.testing.assert_close(corrected[3], key)
        _, reentered = delta_step(torch.tensor([[-100., -100., 100.]]), key, corrected, 0., 0., 0.)
        torch.testing.assert_close(reentered[2], state[2])
        torch.testing.assert_close(reentered[3], state[3])
        # With the specified n update, a new error does not erase recovered content.
        one = torch.ones((1, 1))
        _, new = delta_step(torch.tensor([[100., 0., 0.]]), one, (1-p, p, 0*one, one), 0., 0., 0.)
        self.assertEqual(new[1].item(), 0.)
        self.assertEqual(new[3].item(), 1.)

    def test_gradient_routing_and_gates(self):
        torch.manual_seed(43)
        model = StateModel(4).double()
        x = torch.randn(15,4, dtype=torch.double)
        with torch.no_grad():
            model.theta_rho.fill_(-.4)
            model.theta_eta.fill_(.6)
            model.gamma_q.fill_(-.8)
        events = model.forward_batch_events(x, [15])
        for idx, head in ((2,model.recovery),(3,model.reentry)):
            self.assertTrue((events[:,idx] <= head(x).sigmoid().flatten() + 1e-12).all())
        events[:,1].sum().backward()
        torch.testing.assert_close(model.step.weight.grad, torch.zeros_like(model.step.weight))
        self.assertEqual(model.gamma_q.grad.item(), 0.)
        self.assertGreater(model.projection.weight.grad.norm().item(), 0.)
        optimizer = model.make_optimizer(.001,.01)
        self.assertEqual([g['weight_decay'] for g in optimizer.param_groups],[.01,0.])
        self.assertEqual({id(v) for v in optimizer.param_groups[1]['params']},{id(model.theta_rho),id(model.theta_eta),id(model.gamma_q)})


if __name__ == '__main__':
    unittest.main()
