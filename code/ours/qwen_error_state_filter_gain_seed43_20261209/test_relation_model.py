"""Synthetic checks. Pass --reference when running outside the development tree."""
import argparse
from pathlib import Path
import sys

import torch


def check(reference, device):
    sys.path.insert(0, str(reference))
    from relation_model import RelationReadout, StateModel
    from state_model import StateModel as Original
    from retained_history import select_retained

    torch.manual_seed(43)
    torch.set_num_threads(1)
    lengths = (1, 5, 3)
    e = torch.randn(sum(lengths), 12, device=device, dtype=torch.float64, requires_grad=True)
    original = Original(12).to(e)
    net = StateModel(12, 4).to(e)
    baseline = original.state_dict()
    for name, p in net.named_parameters():
        if name in baseline:
            p.data.copy_(baseline[name])
    torch.testing.assert_close(net.forward_batch_events(e, lengths),
                               original.forward_batch_events(e, lengths), rtol=0, atol=0)
    side = RelationReadout(12, 4, 1).to(e)
    confidence = torch.rand(len(e), 1, dtype=e.dtype, device=device)
    query, key, value = side.project_steps(e)
    naive = []
    start = 0
    for n in lengths:
        for i in range(start, start+n):
            if i == start:
                naive.append(e.new_zeros(12))
                continue
            earlier = slice(start, i)
            weights = (key[earlier] @ query[i]) * confidence[earlier, 0]
            weights = weights / weights.sum()
            weighted_risk = weights[:, None] * confidence[earlier]
            content = (weighted_risk * value[earlier]).sum(0)
            mass = weighted_risk.sum()
            naive.append(torch.cat((content, mass * value[i] - content, content * value[i])))
        start += n
    explicit = torch.stack(naive)
    fast = side.features(e, lengths, confidence)
    torch.testing.assert_close(fast, explicit)
    explicit_grad = torch.autograd.grad(explicit.square().sum(), side.project.weight)[0]
    fast_grad = torch.autograd.grad(fast.square().sum(), side.project.weight)[0]
    torch.testing.assert_close(fast_grad, explicit_grad)
    with torch.no_grad():
        net.step_relation.readout.weight.normal_()
        net.prefix_relation.readout.weight.normal_()
    events = net.forward_batch_events(e, lengths)
    assert torch.all(events[:, 0] <= events[:, 1]+1e-8)
    altered = e.detach().clone()
    altered[4:6] += 100
    moved = net.forward_batch_events(altered, lengths)
    torch.testing.assert_close(moved[:4], events[:4])
    torch.testing.assert_close(moved[6:], events[6:])
    retained_ids = [0, 1, 3, 8]
    unretained_edit = e.detach().clone()
    unretained_edit[2] += 500
    torch.testing.assert_close(net(torch.stack(select_retained(e, retained_ids))),
                               net(torch.stack(select_retained(unretained_edit, retained_ids))))
    for column in (0, 1):
        net.zero_grad(set_to_none=True)
        net.forward_batch_events(e, lengths)[:, column].sum().backward()
        assert e.grad is None
        for name, param in net.named_parameters():
            step_parameter = name.startswith('step.') or name.startswith('step_relation.')
            if (column == 0) == step_parameter:
                assert param.grad is not None and param.grad.isfinite().all() and param.grad.abs().sum() > 0, name
            else:
                assert param.grad is None or param.grad.count_nonzero() == 0, name
    repeated = side.features(e[[1, 2, 1, 2, 3]], (5,), confidence[[1, 2, 1, 2, 3]])
    once = side.features(e[1:4], (3,), confidence[1:4])
    torch.testing.assert_close(repeated[-1], once[-1])
    assert torch.count_nonzero(side.features(e, lengths, torch.zeros_like(confidence))) == 0
    print(f"PASS {device}: zero-residual warm start, explicit history forward/backward, "
          "trajectory boundaries, retained steps, stop gradients, empty and repeated history")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    default = Path(__file__).resolve().parents[3] / 'workspaces/streaming_hd/ours/error_state_filter_simple_events_seed43_20261208'
    parser.add_argument('--reference', type=Path, default=default)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    check(args.reference, args.device)
