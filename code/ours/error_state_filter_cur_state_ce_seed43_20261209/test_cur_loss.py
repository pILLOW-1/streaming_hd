"""Check the compiled loss against a three-state matrix evaluated by autograd."""
import numpy as np
import torch
from torch.nn import functional as F

from cur_loss import full_state_targets, training_loss, StateNLL


def check(device):
    torch.manual_seed(42)
    prefix = ([0, 1, 1, 0, 0, 1], [0], [1, 0], [0, 0, 0])
    lengths = tuple(map(len, prefix))
    labels = np.concatenate([full_state_targets(row) for row in prefix])
    assert labels.tolist() == [0,1,1,2,2,1,0,1,2,0,0,0]
    y = torch.tensor(labels, device=device)
    step = torch.tensor([0,1,0,0,0,0,0,1,0,0,0,0], device=device)
    z = torch.randn((len(y),3), dtype=torch.float64, device=device, requires_grad=True)
    probabilities = []
    for seq in z.split(lengths):
        state = z.new_tensor([1.,0.,0.])
        for q, rho, eta in seq.sigmoid():
            q = q.detach()
            clean, unresolved, recovered = state.unbind()
            zero = torch.zeros_like(q)
            transition = torch.stack((torch.stack((1-q,q,zero)),
                                      torch.stack((zero,q+(1-q)*(1-rho),(1-q)*rho)),
                                      torch.stack((zero,q+(1-q)*eta,(1-q)*(1-eta)))))
            state = state @ transition
            torch.testing.assert_close(state.sum(), z.new_ones(()))
            probabilities.append(state)
    selected = torch.stack(probabilities).gather(1, y[:,None])
    oracle = -selected.log().mean() + F.binary_cross_entropy_with_logits(z[:,0],step.to(z))
    actual = training_loss(z, lengths, step, y)
    torch.testing.assert_close(actual, oracle)
    ga, = torch.autograd.grad(actual, z)
    gb, = torch.autograd.grad(oracle, z)
    torch.testing.assert_close(ga, gb, rtol=1e-10, atol=1e-12)
    gs, = torch.autograd.grad(StateNLL.apply(z,lengths,y), z)
    assert gs[:,0].count_nonzero() == 0 and gs[:,1:].abs().sum() > 0
    # The clean mass falls below FP64 range but its log and loss must stay finite.
    n = 512
    extreme = torch.full((n,3), 60., dtype=z.dtype, device=device, requires_grad=True)
    clean_y = torch.zeros(n,dtype=torch.long,device=device)
    loss = StateNLL.apply(extreme, (n,), clean_y)
    torch.testing.assert_close(loss, extreme.new_tensor(60*(n+1)/2))
    assert torch.autograd.grad(loss, extreme)[0].count_nonzero() == 0


if __name__ == "__main__":
    check("cpu")
    check("cuda")
    print("PASS full-state targets, transitions, loss, stop-gradient, long clean trajectories")
