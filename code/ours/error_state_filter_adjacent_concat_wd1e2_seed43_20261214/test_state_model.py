"""Compare the fast scanner to a three-state Markov-matrix oracle."""
import argparse
import json

import torch
from torch.nn import functional as F

from state_model import StateModel, marginal_bce, native_kernel


def reference(net, rows):
    outputs = []
    for row in rows:
        state = row.new_tensor([1., 0., 0.])  # clean, unresolved, recovered
        previous = torch.zeros_like(row[0])
        for current in row:
            q = net.step(current).squeeze().sigmoid()
            def event(head):
                left, right = head.weight.squeeze(0).chunk(2)
                return (left @ previous + right @ current + head.bias.squeeze()).sigmoid()
            rho, eta = event(net.recovery), event(net.reentry)
            previous = current
            new = q.detach()
            zero = torch.zeros_like(new)
            matrix = torch.stack((
                torch.stack((1-new, new, zero)),
                torch.stack((zero, new+(1-new)*(1-rho), (1-new)*rho)),
                torch.stack((zero, new+(1-new)*eta, (1-new)*(1-eta))),
            ))
            state = state @ matrix
            torch.testing.assert_close(state.sum(), row.new_ones(()), atol=4e-14, rtol=3e-13)
            outputs.append(torch.stack((q, state[1], rho, eta)))
    return torch.stack(outputs)


def run(require_native=False, device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    lib = native_kernel()
    if require_native and lib is None:
        raise RuntimeError("Production check requires the compiled state recurrence")
    width = 13
    model = StateModel(width).to(device=device, dtype=torch.float64)
    assert sum(p.numel() for p in model.parameters()) == 3*(width+1)+2*width
    torch.manual_seed(42)
    for head in (model.step, model.recovery, model.reentry):
        base = torch.nn.Linear(width, 1).to(head.weight)
        torch.testing.assert_close(head.weight[:, -width:], base.weight)
        torch.testing.assert_close(head.bias, base.bias)
    with torch.no_grad():
        for head in (model.recovery, model.reentry):
            assert head.weight[:, :width].count_nonzero() == 0
            head.weight[:, :width].normal_(std=0.12)
    lengths = (6, 1, 8)
    e = torch.randn(sum(lengths), width, device=device, dtype=torch.float64, requires_grad=True)
    rows = e.split(lengths)
    events = model.forward_batch_events(e, lengths)
    oracle = reference(model, rows)
    torch.testing.assert_close(events, oracle, atol=2e-12, rtol=3e-12)
    assert (events[:,1] >= events[:,0]-1e-14).all()
    assert ((events>=0) & (events<=1)).all()

    ys = torch.randint(0, 2, (len(e),), device=device)
    yp = torch.maximum(ys, torch.randint(0, 2, (len(e),), device=device))
    loss = marginal_bce(events[:,:2], ys, yp)
    true_loss = F.binary_cross_entropy(oracle[:,0], ys.to(e)) + F.binary_cross_entropy(oracle[:,1], yp.to(e))
    torch.testing.assert_close(loss, true_loss)
    inputs = tuple(model.parameters()) + (e,)
    upstream = torch.randn_like(events)
    grad_error = 0.
    for a, b in ((loss, true_loss), ((events * upstream).sum(), (oracle * upstream).sum())):
        grads = torch.autograd.grad(a, inputs, retain_graph=True)
        want = torch.autograd.grad(b, inputs, retain_graph=True)
        for actual, expected in zip(grads, want):
            torch.testing.assert_close(actual, expected, rtol=7e-11, atol=3e-12)
            grad_error = max(grad_error, (actual - expected).abs().max().item())

    # Prefix gradients reach earlier event heads via the two states, never Step.
    gs = torch.autograd.grad(events[-1,1], inputs, retain_graph=True)
    assert gs[0].count_nonzero()==gs[1].count_nonzero()==0
    assert gs[2].abs().sum()>1e-8 and gs[4].abs().sum()>1e-8
    assert gs[-1][-4:-1].abs().sum()>1e-8 and gs[-1][:7].count_nonzero()==0
    step_grads = torch.autograd.grad(events[:,0].sum(), inputs, retain_graph=True)
    assert step_grads[0].abs().sum()>1e-8
    assert all(g.count_nonzero()==0 for g in step_grads[2:6])

    # Fixed current step, altered predecessor: only the Step prediction is invariant.
    altered = rows[-1].detach().clone()
    altered[:-1].neg_()
    modified = model.forward_batch_events(altered, [len(altered)])
    torch.testing.assert_close(modified[-1,0], events[-1,0])
    assert (modified[-1,2:] - events[-1,2:]).abs().min() > 1e-8
    assert (modified[-1,1]-events[-1,1]).abs()>1e-8
    trimmed = model.forward_traj(rows[-1][:3])
    torch.testing.assert_close(trimmed, events[7:10,:2])
    assert torch.equal(events[[0,6,7],0], events[[0,6,7],1])

    return dict(status="PASS", device=device, native_cpu_kernel=lib is not None,
                maximum_probability_error=(events-oracle).abs().max().item(),
                maximum_absolute_gradient_error=grad_error, retained_trajectory_reset=True,
                step_prefix_cross_loss_gradients_zero=True, transition_heads_bptt=True,
                causal_prefix_invariance=True, event_heads_adjacent_concat=True,
                marginal_bce_sum=True, no_history_matching=True, parameters_at_5120=3*5121+2*5120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.require_native, args.device), indent=2))
