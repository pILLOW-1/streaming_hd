"""Synthetic forward, independent VJP and cross-loss isolation checks."""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from state_model import StateModel, make_cosine, marginal_bce, native_kernel


def reference(net, rows, cosines, *, stop_cross_grad=True):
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
            clean, unresolved, recovered = (torch.stack((clean, unresolved, recovered)) @ transition).unbind()
            torch.testing.assert_close(clean+unresolved+recovered, e.new_ones(()), rtol=2e-13, atol=3e-15)
            predictions.append(torch.stack((q, unresolved)))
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
                marginal_bce_sum=True, native_1024_step_forward_and_backward_seconds=
                time.perf_counter()-start if native_kernel() is not None else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    print(json.dumps(run(args.require_native, args.device), indent=2))
