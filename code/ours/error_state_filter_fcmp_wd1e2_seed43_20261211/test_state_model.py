"""Check the causal projected mean, zero initialization, and gradient routing."""
import argparse

import torch
from torch.nn import functional as F

from state_model import StateModel, native_kernel, torch_filter


def check(device):
    torch.manual_seed(42)
    lengths = (1, 5, 3, 91)
    e = torch.randn(sum(lengths), 12, device=device, requires_grad=True)
    model = StateModel(e.shape[1]).to(device)
    heads = (model.step, model.recovery, model.reentry)

    def reference(use_memory):
        logits = []
        for trajectory in e.split(lengths):
            memory = trajectory.new_zeros(e.shape[1])
            for t, row in enumerate(trajectory, start=1):
                z = torch.cat([head(row) for head in heads])
                if use_memory:
                    z = z + F.linear(memory, model.memory_weight)
                logits.append(z)
                memory = memory + (row - memory) / t
        z = torch.stack(logits)
        return torch_filter(z.to("cpu", torch.float64), lengths).to(z)

    torch.testing.assert_close(model.forward_batch_events(e, lengths), reference(False))
    with torch.no_grad():
        model.memory_weight.normal_(std=0.15)
    actual = model.forward_batch_events(e, lengths)
    expected = reference(True)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)
    upstream = torch.randn_like(actual)
    params = (*model.parameters(), e)
    for a, b in zip(torch.autograd.grad(actual, params, upstream, retain_graph=True),
                    torch.autograd.grad(expected, params, upstream)):
        torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-5)
    memory_gradient, step_gradient = torch.autograd.grad(
        actual[:, 1].sum(), (model.memory_weight, model.step.weight)
    )
    assert not memory_gradient[0].any() and not step_gradient.any()
    assert memory_gradient[1:].abs().sum() > 0
    print("FCMP causal mean, zero start and gradients verified", device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.require_native:
        assert native_kernel() is not None
    check(args.device)
