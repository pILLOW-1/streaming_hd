"""Compare the GPU scan with a double-precision step loop on synthetic trajectories."""
import torch
from torch.nn import functional as F
from state_model import StateModel,marginal_bce

def reference(model,features,lengths):
    out=[]
    for x in features.split(lengths):
        logits=model.current(x).double()
        source=model.source(x).double()
        normalized=F.normalize(x,dim=-1)
        cosine=(normalized@normalized.T).double()
        q=logits[:,0].sigmoid()
        mass=q.detach()
        active=[]
        for t in range(len(x)):
            if t:
                z=logits[t,1:]+source[:t]
                if model.beta is not None:
                    z=z+cosine[:t,t,None]*model.beta
                rho,eta=z.sigmoid().T
                active=active*(1-rho)+(mass[:t]-active)*eta
                log0=torch.log1p(-active).sum()-F.softplus(logits[t,0].detach())
            else:
                log0=-F.softplus(logits[t,0].detach())
            out.append(torch.stack((q[t],-log0.expm1(),log0.exp(),log0,logits[t,0])))
            active=torch.cat((active,mass[t:t+1])) if t else mass[:1]
    return torch.stack(out)

def check(arm):
    torch.manual_seed(42)
    n=78
    x=torch.randn(n,7,device='cuda')
    model=StateModel(7,arm).cuda()
    if model.beta is not None:
        model.beta.data.copy_(x.new_tensor([.25,-.3]))
    torch.nn.init.normal_(model.source.weight,std=.1)
    y=torch.arange(n,device=x.device)%7==0
    c=(torch.arange(n,device=x.device)%5==0)|y
    actual=model.forward_batch_events(x,[71,1,6])
    expect=reference(model,x,[71,1,6])
    torch.testing.assert_close(actual,expect,rtol=4e-5,atol=4e-6)
    for a,b in zip(torch.autograd.grad(marginal_bce(actual,y,c),tuple(model.parameters())),
                   torch.autograd.grad(marginal_bce(expect,y,c),tuple(model.parameters()))):
        torch.testing.assert_close(a,b,rtol=8e-5,atol=8e-6)
    print('PASS',arm,flush=True)

if __name__=='__main__':
    check('SourceCosine')
    check('SourceOnly')
