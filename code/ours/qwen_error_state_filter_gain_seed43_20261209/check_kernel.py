"""Check retained-history causality, grouping, fitting masks and state support."""
import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch

from fit_kernel import initialize,fit_heads
from kernel_model import LANDMARKS,StateModel


def main(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(13)
    width = 16
    model = StateModel(width).to(device)
    rows = [torch.randn(20,2*width+160,device=device) for _ in range(12)]
    for row in rows:
        row[:,-8:] = 1
    parent = {"step.weight":torch.randn(1,width),"step.bias":torch.zeros(1)}
    chosen = initialize(model,rows,parent)
    assert sum(len(v) for v in chosen.values())==LANDMARKS
    assert all(len(v)==len(set(v)) for v in chosen.values())
    pool = torch.nn.functional.normalize(rows[0][:,:width].cpu())
    q = torch.nn.functional.linear(rows[0][:,:width].cpu(),parent["step.weight"],parent["step.bias"]).sigmoid()
    reference = torch.nn.functional.pad((pool*q.square()).cumsum(0)[:-1],(0,0,1,0))
    _,small = model.views(rows[0])
    sim = (pool*torch.nn.functional.normalize(reference)).sum(dim=1)
    torch.testing.assert_close(small[:,3].cpu(),sim,rtol=2e-5,atol=2e-6)
    y = np.tile([0,1,0,0,1],48)
    c = np.maximum(y,np.tile([0,0,1,0,1],48))
    counts = fit_heads(model,rows,SimpleNamespace(y=y,c=c))
    assert counts==[240,int((y==0).sum()-(y[::20]==0).sum())]
    a,b = rows[:2]
    with torch.inference_mode():
        combined = model.forward_batch_events(torch.cat((a,b)),[len(a),len(b)])
        separate = torch.cat([model.forward_batch_events(r,[len(r)]) for r in (a,b)])
        torch.testing.assert_close(combined,separate,rtol=2e-5,atol=2e-6)
        shortened = model.forward_batch_events(b[:11],[11])
        torch.testing.assert_close(shortened,separate[len(a):len(a)+11],rtol=2e-5,atol=2e-6)
        assert (combined[:,1]>=combined[:,0]).all()
        assert torch.equal(combined[[0,20],0],combined[[0,20],1])
        assert torch.isfinite(combined).all()
    print("PASS deterministic TRAIN landmarks, masks, causality, trajectory reset and ordered marginals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    main(p.parse_args().device)
