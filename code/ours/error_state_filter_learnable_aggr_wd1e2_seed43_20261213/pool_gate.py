"""Check the learned pool and both loss gradient paths before GPU fits."""
import torch
from learnable_pool import Detector

def gate(device):
    torch.manual_seed(42)
    model = Detector(12).to(device).eval()
    tokens = torch.randn(14, 12, device=device)
    lengths = [3, 1, 4, 2, 4]
    e = model.pool(tokens, lengths)
    reference = torch.stack([(h * model.token_scorer(h).softmax(dim=0)).sum(0)
                             for h in tokens.split(lengths)])
    torch.testing.assert_close(e, reference)
    model.train()
    e = model.pool(tokens, lengths)
    scores = model.forward_batch_events(e, [3, 2])
    ps = tuple(model.token_scorer.parameters())
    grads = torch.autograd.grad(scores[:,1].mean(), (model.step.weight, *ps), retain_graph=True)
    assert grads[0].abs().max() == 0 and grads[1].abs().max() > 0
    assert torch.autograd.grad(scores[:,0].mean(), ps)[0].abs().max() > 0
    assert model.token_scorer[1].num_batches_tracked.item() == 1
    print('Learned pool, packed boundaries, BN and detached gradient gate passed', flush=True)

if __name__ == '__main__':
    gate('cuda' if torch.cuda.is_available() else 'cpu')
