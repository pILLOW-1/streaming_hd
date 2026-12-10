"""Check the fused production scan against direct automatic differentiation."""
import argparse
import torch
from state_model import StateModel, reference_scan
from kernels import MemoryScan

def check():
    torch.manual_seed(42)
    lengths=(1,3,21,32)
    z=torch.randn(sum(lengths),3,device='cuda',requires_grad=True)
    v=(torch.randn(sum(lengths),128,device='cuda')*.12).requires_grad_()
    offsets=torch.tensor([0,1,4,25,57],device='cuda',dtype=torch.int32)
    output=MemoryScan.apply(z,v,offsets)
    oz=z.detach().cpu().double().requires_grad_()
    ov=v.detach().cpu().double().requires_grad_()
    reference=reference_scan(oz,ov,lengths)
    upstream=torch.randn_like(output)
    grads=torch.autograd.grad(output,(z,v),upstream,retain_graph=True)
    expected=torch.autograd.grad(reference,(oz,ov),upstream.cpu().double())
    torch.testing.assert_close(output.double().cpu(),reference,rtol=2e-5,atol=3e-6)
    for a,b in zip(grads,expected):
        torch.testing.assert_close(a.double().cpu(),b,rtol=5e-4,atol=2e-5)
    assert not torch.autograd.grad(output[:,1].sum(),z)[0][:,0].any()
    net=StateModel(8).cuda()
    rows=[torch.randn(n,8,device='cuda') for n in lengths]
    net.fit_train_statistics(rows)
    combined=torch.cat(rows)
    torch.testing.assert_close(net.mu,combined.mean(0))
    torch.testing.assert_close(net.sigma,combined.std(0,unbiased=False))
    assert net.projection.weight.ne(0).any()
    print('PASS production forward, backward, detached q, train stats',flush=True)

if __name__=='__main__':
    check()
