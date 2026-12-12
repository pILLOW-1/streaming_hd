import torch
from state_model import StateModel,Memory,torch_filter
from torch.nn.functional import normalize

def check():
    torch.manual_seed(42)
    model=StateModel(12).cuda()
    rows=torch.randn(15,12,device='cuda')
    lens=[4,1,10]
    base=torch.cat([h(rows) for h in (model.step,model.recovery,model.reentry)],1)
    torch.testing.assert_close(model.forward_batch_events(rows,lens),torch_filter(base.double(),lens).float(),atol=2e-6,rtol=1e-5)
    torch.nn.init.normal_(model.readout.weight)
    k,r,v,b=model.project(rows).split([32,32,32,1],1)
    answers=[]
    t=0
    for n in lens:
        M=rows.new_zeros(32,32)
        for _ in range(n):
            key=normalize(k[t],dim=0)
            answers.append(M@normalize(r[t],dim=0))
            M=M+b[t].sigmoid()*torch.outer(v[t].tanh()-M@key,key)
            t+=1
    ref=torch_filter((base+model.readout(torch.stack(answers))).double(),lens).float()
    fast=model.forward_batch_events(rows,lens)
    torch.testing.assert_close(fast,ref,atol=2e-6,rtol=1e-5)
    g=torch.randn_like(ref)
    params=[model.project.weight,model.readout.weight]
    for a,b in zip(torch.autograd.grad(fast,params,g),torch.autograd.grad(ref,params,g)):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)
    assert not any(p.requires_grad for h in (model.step,model.recovery,model.reentry) for p in h.parameters())
