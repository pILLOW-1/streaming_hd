"""Synthetic checks for age/content memory on retained-step trajectories."""

import unittest

import torch

from state_model import Memory, StateModel, advance_memory, log_age_basis, relation_features, write_observed


class DeltaAgeContentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    def test_zero_memory_readouts_reproduce_current_step_filter(self):
        x = torch.randn(13, 6, dtype=torch.float64)
        model = StateModel(6).double()
        model.fit_train_statistics([x[:4], x[4:]])
        torch.testing.assert_close(model.mu, x.mean(0))
        torch.testing.assert_close(model.sigma, x.std(0, unbiased=False))
        lengths = [3, 1, 9]
        actual = model.forward_batch_events(x, lengths)

        # Original three unmodulated current-step heads and probability flows.
        expected = []
        for row in x.split(lengths):
            p = omega = row.new_zeros(())
            for e in row:
                q, rho, eta = [
                    head(e).sigmoid().squeeze(-1)
                    for head in (model.step, model.recovery, model.reentry)
                ]
                p, omega = (
                    q + (1 - q) * (p * (1 - rho) + omega * eta),
                    (1 - q) * (p * rho + omega * (1 - eta)),
                )
                expected.append(torch.stack((q, p, rho, eta)))
        torch.testing.assert_close(actual[:, :4], torch.stack(expected))

    def test_vectorized_training_matches_original_loop_outputs_and_gradients(self):
        lengths = (1, 3, 61, 2, 21)
        for arm in ('age', 'content', 'both'):
            model = StateModel(7, arm).double()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name.startswith(('age_', 'relation_')):
                        param.uniform_(-0.8, 0.8)
            x = torch.randn(sum(lengths), 7, dtype=torch.float64, requires_grad=True)
            targets = torch.randint(0, 2, (len(x), 2), dtype=torch.float64)
            targets[:, 0] *= targets[:, 1]
            targets[:4] = x.new_tensor([[1,1], [0,1], [0,0], [0,1]])
            from torch.nn.utils.rnn import pad_sequence
            padded = pad_sequence(x.split(lengths), batch_first=True)
            gold = pad_sequence(targets.split(lengths), batch_first=True)
            slow = model._rollout(padded, lengths, True, gold)
            ref = torch.cat([row[:n] for row, n in zip(slow, lengths)])
            got = model.training_batch_events(x, lengths, targets, diagnostics=True)
            torch.testing.assert_close(got, ref, rtol=1e-10, atol=1e-11)
            coefficients = torch.randn_like(ref)
            variables = (x, *model.parameters())
            want = torch.autograd.grad(ref, variables, coefficients)
            actual = torch.autograd.grad(got, variables, coefficients)
            for grad, expected in zip(actual, want):
                torch.testing.assert_close(grad, expected, rtol=1e-9, atol=1e-10)

    def test_current_features_cannot_change_earlier_outputs(self):
        model = StateModel(4).double()
        with torch.no_grad():
            model.relation_rho.normal_(std=0.1)
            model.age_eta.normal_(std=0.1)
        x = torch.randn(7, 4, dtype=torch.float64)
        perturbed = x.clone()
        perturbed[4:] += 2.5
        original = model.forward_batch_events(x, [7])
        changed = model.forward_batch_events(perturbed, [7])
        torch.testing.assert_close(original[:4], changed[:4])

    def test_conditional_content_and_ages_under_mixed_probability_flows(self):
        key, m, n = torch.eye(3, dtype=torch.float64).split(1)
        p = key.new_tensor([0.6])
        previous = Memory(p, p / 3, m, n, p * 0 + 3, p * 0 + 4)
        # q=.25, rho=1/3, eta=.5; U receives new, staying and re-entering mass.
        new, stay_u, reenter, repair, stay_r = [
            key.new_tensor([x]) for x in (0.25, 0.3, 0.075, 0.15, 0.075)
        ]
        after = advance_memory(previous, key, new, stay_u, reenter, repair, stay_r)
        torch.testing.assert_close(after.p, new + stay_u + reenter)
        torch.testing.assert_close(after.omega, repair + stay_r)
        torch.testing.assert_close(after.m, (new * key + stay_u * m + reenter * n) / 0.625)
        torch.testing.assert_close(after.n, (repair * m + stay_r * n) / 0.225)
        torch.testing.assert_close(after.age, stay_u * 4 / 0.625)
        torch.testing.assert_close(after.recovered_age, stay_r * 5 / 0.225)

    def test_new_stay_repair_stay_reenter_and_zero_mass(self):
        prior_key, current_key = torch.eye(2, dtype=torch.float64).split(1)
        zero = prior_key.new_zeros(1)
        one = zero + 1
        empty = Memory(zero, zero, prior_key * 0, prior_key * 0, zero, zero)
        still_empty = advance_memory(empty, prior_key, zero, zero, zero, zero, zero)
        for field in still_empty:
            torch.testing.assert_close(field, torch.zeros_like(field))
        born = advance_memory(empty, prior_key, one, zero, zero, zero, zero)
        torch.testing.assert_close(born.m, prior_key)
        torch.testing.assert_close(born.age, zero)
        u = advance_memory(born, current_key, zero, one, zero, zero, zero)
        torch.testing.assert_close(u.m, prior_key)
        torch.testing.assert_close(u.age, one)
        repaired = advance_memory(u, current_key, zero, zero, zero, one, zero)
        torch.testing.assert_close(repaired.n, prior_key)
        torch.testing.assert_close(repaired.recovered_age, zero)
        recovered = advance_memory(repaired, current_key, zero, zero, zero, zero, one)
        torch.testing.assert_close(recovered.recovered_age, one)
        again = advance_memory(recovered, current_key, zero, zero, one, zero, zero)
        torch.testing.assert_close(again.m, prior_key)
        torch.testing.assert_close(again.age, zero)
        torch.testing.assert_close(again.n, current_key * 0)

    def test_log_age_knots_interpolation_and_saturation(self):
        ages = torch.tensor([0., 1., 3., 7., 15., 127., 2.**1.5 - 1], dtype=torch.float64)
        basis = log_age_basis(ages)
        expected = torch.eye(5, dtype=ages.dtype)
        torch.testing.assert_close(basis[:5], expected)
        torch.testing.assert_close(basis[5], expected[4])
        torch.testing.assert_close(basis[6], (expected[1] + expected[2]) / 2)

    def test_prefix_gradient_does_not_update_step_head(self):
        model = StateModel(5).double()
        x = torch.randn(22, 5, dtype=torch.float64)
        with torch.no_grad():
            for p in (model.age_rho, model.age_eta, model.relation_rho, model.relation_eta):
                p.normal_(std=0.03)
        p = model.forward_batch(x, [9, 13])[:, 1]
        p.mean().backward()
        for step_param in model.step.parameters():
            grad = step_param.grad
            if grad is not None:
                torch.testing.assert_close(grad, torch.zeros_like(grad))
        for name in ('age_rho', 'age_eta', 'relation_rho', 'relation_eta', 'projection.weight'):
            grad = dict(model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0., name)

    def test_ragged_rows_reset_and_do_not_read_padding(self):
        model = StateModel(4).double()
        with torch.no_grad():
            model.relation_rho.fill_(0.03)
            model.age_eta.fill_(0.25)
        padded = torch.randn(3, 8, 4, dtype=torch.float64)
        lengths = [1, 7, 4]
        for row, n in zip(padded, lengths):
            row[n:] = float('nan')
        actual = model.forward_padded(padded, lengths, diagnostics=True)
        for row, events, n in zip(padded, actual, lengths):
            expected = model.forward_batch_events(row[:n], [n], diagnostics=True)
            torch.testing.assert_close(events[:n], expected)
            torch.testing.assert_close(events[n:], torch.zeros_like(events[n:]))
            # There is no memory at a trajectory's first position, even if its
            # input key or the learned knot at age zero is nonzero.
            torch.testing.assert_close(events[0, 2:4], events[0, 8:10])

    def test_ablation_parameter_counts_and_adam_groups(self):
        width = 7
        expected_extra = {'control': 0, 'age': 10, 'content': 32 * width + 192,
                          'both': 32 * width + 202}
        for variant, count in expected_extra.items():
            with self.subTest(variant=variant):
                model = StateModel(width, variant=variant)
                base = [p for h in (model.step, model.recovery, model.reentry) for p in h.parameters()]
                self.assertEqual(sum(p.numel() for p in model.parameters()), 3 * (width + 1) + count)
                groups = model.make_optimizer().param_groups
                self.assertEqual({id(p) for p in groups[0]['params']}, {id(p) for p in base})
                self.assertEqual((groups[0]['lr'], groups[0]['weight_decay']), (1e-3, 1e-2))
                self.assertEqual(len(groups), 2 if count else 1)
                if count:
                    self.assertEqual((groups[1]['lr'], groups[1]['weight_decay']), (1e-2, 0.0))
                    self.assertEqual(sum(p.numel() for p in groups[1]['params']), count)

    def test_historical_writes_are_strictly_lagged_and_eval_refuses_them(self):
        model = StateModel(5).double()
        x = torch.randn(8, 5, dtype=torch.float64)
        labels = x.new_tensor([[0,0], [1,1], [0,1], [0,0], [0,0], [0,1], [0,1], [1,1]])
        # At zero memory weights the *scored* scalar filter is free-running even on TRAIN.
        torch.testing.assert_close(model.training_batch_events(x, [7,1], labels),
                                   model.forward_batch_events(x, [7,1]))
        with torch.no_grad():
            model.age_rho.fill_(1.)
            model.age_eta.fill_(2.)
        observed = model.training_batch_events(x, [7,1], labels, diagnostics=True)
        torch.testing.assert_close(observed[:,4], x.new_tensor([0,0,0,1,0,0,0,0]))
        torch.testing.assert_close(observed[:,5], x.new_tensor([0,0,0,0,0,1,0,0]))
        changed = labels.clone()
        changed[3:7] = 1
        other = model.training_batch_events(x, [7,1], changed, diagnostics=True)
        torch.testing.assert_close(observed[:4], other[:4])
        torch.testing.assert_close(observed[7:], other[7:])
        self.assertNotEqual(observed[4,2].item(), other[4,2].item())
        observed[:,1].mean().backward()
        for param in model.step.parameters():
            if param.grad is not None:
                torch.testing.assert_close(param.grad, torch.zeros_like(param))
        model.eval()
        with self.assertRaises(RuntimeError):
            model.training_batch_events(x, [7,1], labels)

    def test_observed_source_content_moves_across_states_and_reentry_resets_age(self):
        keys = torch.eye(5)
        zero = keys.new_zeros(1)
        empty = Memory(zero, zero, keys[:1]*0, keys[:1]*0, zero, zero)
        memory = empty
        for t, pair in enumerate([[1,1], [0,1], [0,0], [0,0], [0,1]]):
            memory = write_observed(memory, keys[t:t+1], keys.new_tensor([pair]))
            torch.testing.assert_close(memory.m if pair[1] else memory.n, keys[:1])
        self.assertEqual(memory.age.item(), 0)
        unknown = write_observed(empty, keys[:1], keys.new_tensor([[0,1]]))
        self.assertEqual(unknown.p.item(), 1)
        self.assertEqual(torch.count_nonzero(relation_features(keys[:1], unknown.m)).item(), 0)


if __name__ == "__main__":
    unittest.main()
