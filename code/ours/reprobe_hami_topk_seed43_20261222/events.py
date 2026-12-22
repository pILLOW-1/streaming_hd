import torch
from torch import nn
from models import ReProbe

class Arm(ReProbe):
    def __init__(self,k,width):
        assert k=='HaMITopK'
        super().__init__(width)
        self.scorer=nn.Sequential(nn.Linear(width,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,1),nn.Sigmoid())

    def select(self,tokens,mask):
        x=tokens[mask]
        bn=self.scorer[1]
        singleton=self.training and len(x)==1
        if singleton:bn.eval()
        try:s=self.scorer(x).flatten()
        finally:
            if singleton:bn.train()
        scores=tokens.new_zeros(mask.shape).masked_scatter(mask,s)
        n=mask.sum(1)
        k=n//10+1
        width=tokens.shape[1]//10+1
        vals,ix=scores.masked_fill(~mask,-1.).topk(width,dim=1)
        valid=torch.arange(width,device=x.device)[None,:]<k[:,None]
        self.m=(vals*valid).sum(1)/k
        adjacent=mask[:,1:] & mask[:,:-1] & (n[:,None]>8)
        self.smooth=.0008*((scores[:,1:]-scores[:,:-1]).square()*adjacent).sum()
        ix=ix.masked_fill(~valid,mask.shape[1]).sort(dim=1).values.masked_fill(~valid,0)
        return tokens.gather(1,ix[:,:,None].expand(-1,-1,tokens.size(-1))),valid

    def forward(self,tokens,mask):
        return super().forward(*self.select(tokens,mask))

    def aux(self,y,full):
        pos=full.sum()
        sq=self.m.square()
        return (y*(1-sq)).sum()/pos.clamp_min(1)+((1-y)*sq).sum()/(len(full)-pos).clamp_min(1)+2*self.smooth/len(full)

def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ref=ReProbe(8).eval()
    torch.manual_seed(42)
    net=Arm('HaMITopK',8).eval()
    for k,v in ref.state_dict().items():assert torch.equal(net.state_dict()[k],v)
    x=torch.randn(4,25,8)
    mask=torch.arange(25)[None,:]<torch.tensor([[1],[8],[10],[25]])
    y=torch.tensor([0.,1.,0.,1.])
    with torch.no_grad():
        a,b=net.select(x,mask)
        assert b.sum(1).tolist()==[1,1,2,3]
        sm=0.;scores=[]
        for i,row in enumerate(x):
            u=row[mask[i]]
            s=net.scorer(u).flatten()
            v,ix=s.topk(len(u)//10+1)
            scores.append(v.mean())
            torch.testing.assert_close(a[i,b[i]],u[ix.sort().values])
            if len(u)>8:sm+=.0008*s.diff().square().sum()
        target=sum(1-scores[i]**2+scores[i-1]**2 for i in (1,3))/2+sm/2
        torch.testing.assert_close(net.aux(y,y),target)
        q=ref(a,b)
        x[~mask]=100
        torch.testing.assert_close(net(x,mask),q)
    z=net.train()(x,mask)
    z.sum().backward()
    assert all(p.grad is None for p in net.scorer.parameters())
    net.aux(y,y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.scorer[0].weight.grad.norm()>0
    print('ISOLATED PASS',flush=True)
