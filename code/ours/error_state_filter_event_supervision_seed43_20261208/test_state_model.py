"""Synthetic forward, independent VJP and cross-loss isolation checks."""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from state_model import StateModel, event_risk_masks, event_supervised_loss, make_cosine, marginal_bce, native_kernel


def reference(net, rows, cosines, *, stop_cross_grad=True, return_events=False):
    """Complete transition matrix oracle; turning off detach gives the original model."""
    def shared_value(value):
        return value.detach() if stop_cross_grad else value

    predictions = []
    for e, cosine in zip(rows, cosines):
        c = torch.as_tensor(cosine, dtype=e.dtype, device=e.device)
        clean = e.new_ones(())
        unresolved = recovered = e.new_zeros(())
        prior_q = []
        for t, current in enumerate(e):
            temperature = F.softplus(net.lambda_raw)
            if prior_q:
                total = (torch.stack(prior_q) * torch.exp(temperature*c[t, :t])).sum()
                s = torch.log(total)/temperature
            else:
                s = e.new_zeros(())
            q = torch.sigmoid(net.step(current).squeeze(-1) - net.alpha*shared_value(unresolved)*shared_value(s))
            rho = torch.sigmoid(net.recovery(current).squeeze(-1) + net.beta_rho*s)
            eta = torch.sigmoid(net.reentry(current).squeeze(-1) + net.beta_eta*s)
            new = shared_value(q)
            transition = torch.stack((
                torch.stack((1-new, new, new*0)),
                torch.stack((new*0, new+(1-new)*(1-rho), (1-new)*rho)),
                torch.stack((new*0, new+(1-new)*eta, (1-new)*(1-eta))),
            ))
            state = torch.stack((clean, unresolved, recovered))
            clean, unresolved, recovered = (state @ transition).unbind()
            torch.testing.assert_close(clean+unresolved+recovered, e.new_ones(()), rtol=2e-13, atol=3e-15)
            event = (q, unresolved, rho, eta) if return_events else (q, unresolved)
            predictions.append(torch.stack(event))
            prior_q.append(shared_value(q))
    return torch.stack(predictions)


def run(require_native=False, device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    if require_native and native_kernel() is None:
        raise RuntimeError("Production gate requires native C++ filtering")
    width = 13
    model = StateModel(width).to(device=device, dtype=torch.float64)
    with torch.no_grad():
        model.alpha.fill_(0.27)
        model.beta_rho.fill_(-0.63)
        model.beta_eta.fill_(0.39)
        model.lambda_raw.fill_(0.72)
    lengths = [1, 7, 12, 2]
    rows = [torch.randn(n, width, device=device, dtype=torch.float64) for n in lengths]
    rows[1][3].zero_()  # A zero pooled vector must have finite cosine.
    cosines = [make_cosine(e) for e in rows]
    actual = model.forward_batch(torch.cat(rows), lengths, cosines)
    expect = reference(model, rows, cosines)
    torch.testing.assert_close(actual, expect, rtol=2e-12, atol=3e-14)
    params = tuple(model.parameters())
    old_forward = reference(model, rows, cosines, stop_cross_grad=False)
    torch.testing.assert_close(expect.detach(), old_forward.detach(), rtol=0, atol=0)
    # Supervise only the tails. Compare all ten parameter gradients against
    # independently composed matrix products over the three latent states.
    last = np.cumsum(lengths)-1
    probe = torch.zeros_like(actual)
    probe[last] = torch.randn(len(lengths), 2, device=device, dtype=actual.dtype)
    grads_a = torch.autograd.grad(actual, params, probe, retain_graph=True)
    grads_e = torch.autograd.grad(expect, params, probe)
    for ga, ge in zip(grads_a, grads_e):
        torch.testing.assert_close(ga, ge, rtol=3e-10, atol=3e-13)
        assert ga.abs().sum() > 0
    isolated = model.forward_traj(rows[2], cosines[2])
    torch.testing.assert_close(isolated, actual[8:20], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        model.forward_traj(rows[2][:5]), isolated[:5], rtol=1e-8, atol=2e-9
    )
    starts = [0, 1, 8, 20]
    torch.testing.assert_close(actual[starts, 0], actual[starts, 1], rtol=0, atol=0)
    assert ((actual[:,1] >= actual[:,0]) & (actual[:,1] <= 1) & (actual[:,0] >= 0)).all()
    yt = torch.randint(0, 2, (len(actual),), device=device)
    yp = torch.maximum(yt, torch.randint_like(yt, 0, 2))
    loss = marginal_bce(actual, yt, yp)
    explicit = F.binary_cross_entropy(actual[:,0], yt.to(actual)) + F.binary_cross_entropy(actual[:,1], yp.to(actual))
    torch.testing.assert_close(loss, explicit)
    events = model.forward_batch_events(torch.cat(rows), lengths, cosines)
    oracle = reference(model, rows, cosines, return_events=True)
    torch.testing.assert_close(events, oracle, rtol=2e-12, atol=3e-14)
    torch.testing.assert_close(events[:, :2], actual, rtol=0, atol=0)
    assert (events[:, 2:] >= 0).all() and (events[:, 2:] <= 1).all()
    directions = torch.randn_like(events)
    native_vjp = torch.autograd.grad(events, params, directions, retain_graph=True)
    oracle_vjp = torch.autograd.grad(oracle, params, directions, retain_graph=True)
    for a, b in zip(native_vjp, oracle_vjp):
        torch.testing.assert_close(a, b, rtol=3e-10, atol=3e-13)

    # Each trajectory begins clean; step 0 may immediately introduce an error.
    # Use deliberately unequal U/R counts and an adjacent pair of singleton/long
    # trajectories to test separate normalization and resets at boundaries.
    step_labels = [[1], [0,1,0,0,0,0,0], [0,0,1,0,0,1,0,0,0,0,0,1], [0,0]]
    prefix_labels = [[1], [0,1,1,0,0,1,1], [0,0,1,0,1,1,1,1,0,0,1,1], [0,0]]
    yt = torch.tensor(sum(step_labels, []), device=device)
    yp = torch.tensor(sum(prefix_labels, []), device=device)
    us, rs, idx = [], [], 0
    for steps, prefixes in zip(step_labels, prefix_labels):
        for t, step in enumerate(steps):
            if not step and t and prefixes[t-1]:
                us.append(idx)
            elif not step and any(prefixes[:t]):
                rs.append(idx)
            idx += 1
    u, r = event_risk_masks(yt, yp, lengths)
    assert u.nonzero().flatten().tolist() == us
    assert r.nonzero().flatten().tolist() == rs
    assert len(us) != len(rs) and len(us) > 0 and len(rs) > 0
    event_loss = event_supervised_loss(events, yt, yp, lengths)
    oracle_loss = (marginal_bce(oracle[:, :2], yt, yp)
                   + F.binary_cross_entropy(oracle[us, 2], (1-yp[us]).to(oracle))
                   + F.binary_cross_entropy(oracle[rs, 3], yp[rs].to(oracle)))
    torch.testing.assert_close(event_loss, oracle_loss, rtol=2e-12, atol=3e-14)
    actual_grad = torch.autograd.grad(event_loss, params, retain_graph=True)
    oracle_grad = torch.autograd.grad(oracle_loss, params)
    for a, b in zip(actual_grad, oracle_grad):
        torch.testing.assert_close(a, b, rtol=3e-10, atol=3e-13)
    aux = event_loss - marginal_bce(events[:, :2], yt, yp)
    aux_grad = torch.autograd.grad(aux, params, retain_graph=True)
    for name, grad in zip(dict(model.named_parameters()), aux_grad):
        if name in {"step.weight", "step.bias", "alpha"}:
            assert (grad == 0).all(), name
        else:
            assert grad.abs().sum() > 1e-14, name
    for targets_s, targets_p, risk_lengths in (
        ([1,0,0], [1,0,0], [1,1,1]),  # neither head gets direct supervision
        ([1,0,0], [1,1,0], [3]),      # only correction gets supervision
        ([1,1,0], [1,1,0], [3]),      # current new errors excluded
    ):
        ys = torch.tensor(targets_s, device=device)
        ps = torch.tensor(targets_p, device=device)
        au, ar = event_risk_masks(ys, ps, risk_lengths)
        part = events[:3].detach().clone().requires_grad_()
        direct = event_supervised_loss(part, ys, ps, risk_lengths)
        expected = marginal_bce(part[:, :2], ys, ps)
        for mask, col, target in ((au,2,1-ps), (ar,3,ps)):
            if mask.any():
                expected = expected + F.binary_cross_entropy(part[mask,col], target[mask].to(part))
        torch.testing.assert_close(direct, expected)
        grads = torch.autograd.grad(direct, part)[0]
        assert torch.isfinite(grads).all()
        assert (grads[~au,2] == 0).all() and (grads[~ar,3] == 0).all()
    names = list(dict(model.named_parameters()))
    step_parameters = {"step.weight", "step.bias", "alpha"}
    for column, targets in ((0, yt), (1, yp)):
        objective = F.binary_cross_entropy(actual[:, column], targets.to(actual))
        gradients = torch.autograd.grad(objective, params, retain_graph=True)
        for name, gradient in zip(names, gradients):
            active = (name in step_parameters) == (column == 0)
            if active:
                assert gradient.abs().sum() > 1e-14, name
            else:
                assert (gradient == 0).all(), name

    # A final Step sees past q and p in its value but cannot differentiate into
    # earlier steps. Prefix must retain genuine transition BPTT across time.
    x = rows[2].clone().requires_grad_()
    last_prediction = model.forward_traj(x, cosines[2])[-1]
    step_derivative = torch.autograd.grad(last_prediction[0], x, retain_graph=True)[0]
    prefix_derivative = torch.autograd.grad(last_prediction[1], x)[0]
    assert (step_derivative[:-1] == 0).all() and step_derivative[-1].abs().sum() > 0
    assert (prefix_derivative[1:-1].abs().sum(1) > 0).all()
    # In the first position no previous state can transition, and q is detached.
    assert (prefix_derivative[0] == 0).all()
    with torch.no_grad():
        changed = copy.deepcopy(model)
        changed.step.bias.add_(0.25)
        assert (changed.forward_traj(rows[2], cosines[2])[-1,1] - isolated[-1,1]).abs() > 1e-7
        changed = copy.deepcopy(model)
        changed.recovery.bias.add_(0.25)
        assert (changed.forward_traj(rows[2], cosines[2])[-1,0] - isolated[-1,0]).abs() > 1e-7
    initial = StateModel(width)
    torch.testing.assert_close(F.softplus(initial.lambda_raw), torch.tensor(1.0))
    assert initial.alpha.item() == initial.beta_rho.item() == initial.beta_eta.item() == 0
    start = time.perf_counter()
    if native_kernel() is not None:
        # Exercise real-size history, using CPU recurrences and actual full VJP.
        e = torch.randn(1024, width, device=device, dtype=torch.float64)
        cosine = make_cosine(e)
        y = model.forward_traj(e, cosine)
        g = torch.autograd.grad(y[-1, 1], params)
        assert all(torch.isfinite(v).all() for v in g)
        assert torch.isfinite(y).all()
    return dict(status="PASS", native_cpu_kernel=native_kernel() is not None, device=device,
                maximum_probability_error=(actual-expect).abs().max().item(),
                maximum_absolute_gradient_error=max((a-b).abs().max().item() for a,b in zip(grads_a,grads_e)),
                prefix_transition_BPTT=True, causal_prefix_invariance=True,
                original_forward_equal=True, cross_loss_gradients_zero=True,
                prefix_lambda_gradient_nonzero=True, earlier_step_gradient_zero=True,
                cross_head_forward_sensitivity=True,
                independent_trajectory_reset=True, zero_cosine_safe=True, probability_bounds=True,
                risk_sets_and_separate_means_pass=True, event_objective_vjp_matches_oracle=True,
                four_event_vjp_matches_oracle=True, empty_risk_sets_safe=True, event_heads_direct_supervision=True,
                marginal_bce_sum=True, native_1024_step_forward_and_backward_seconds=
                time.perf_counter()-start if native_kernel() is not None else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    print(json.dumps(run(args.require_native, args.device), indent=2))
