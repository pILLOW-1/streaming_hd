import torch,numpy as np
def auxiliary(k,p,s,c,lengths):
 i=torch.arange(len(c),device=p.device)
 first=torch.zeros_like(c,dtype=torch.bool)
 first[np.cumsum([0]+lengths[:-1])]=True
 prev=p.roll(1).masked_fill(first,0)
 cont=(prev*s/p.clamp_min(1e-15)).clamp(0,1)
 assert torch.isfinite(cont).all()
 start=first | (c.roll(1)==0)
 j=torch.cummax(torch.where(start,i,0),0).values
 a=-(1-cont).clamp_min(1e-14).log()
 b=-cont.clamp_min(1e-14).log()
 if k=='O1':cost=torch.where(start,a,b)
 else:
  run=b.cumsum(0)
  cost=(a[j]+(run-run[j]))/(i-j+1 if k=='O2' else 10.)
 return (cost*c).mean()
def check():
 p=torch.tensor([.5,.5,.5,.5,.5],dtype=torch.double,requires_grad=True)
 s=torch.full_like(p,.75,requires_grad=True)
 c=torch.tensor([1,1,0,1,1])
 for k,target in [('O1',-np.log(.75*.25)/5),('O2',-np.log(.75**.5*.25)/5),('O3',-np.log(.75*.25)/50)]:
  cost=auxiliary(k,p,s,c,[4,1])
  assert abs(cost.item()-target)<1e-8
  assert all(torch.isfinite(x).all()for x in torch.autograd.grad(cost,[p,s]))

