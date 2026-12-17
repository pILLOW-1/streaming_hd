from worker import *
from torch import nn
from torch.nn import functional as F
from state_model import _NativeFilter,Interval

def block(rows,ids):
 xs=[rows[i]for i in ids]
 return torch.cat(xs),tuple(map(len,xs))

class Events(nn.Module):
 def __init__(self,k,d=5120):
  super().__init__()
  self.k=k
  self.rho=nn.Linear(d,1)
  self.eta=nn.Linear(d,1)
  self.history=nn.Parameter(torch.zeros(2,d))
 def forward(self,b,q,y=None):
  e,lens=b
  now=torch.cat((self.rho(e),self.eta(e)),1)
  h=F.linear(e,self.history).double()
  n=torch.tensor(lens,device=e.device)
  starts=torch.repeat_interleave(n.cumsum(0)-n,n,output_size=len(e))
  prior=F.pad(h.cumsum(0)[:-1],(0,0,1,0))
  mean=(prior-prior[starts])/(torch.arange(len(e),device=e.device)-starts).clamp_min(1)[:,None]
  z=torch.cat((q.detach()[:,None],(now+mean.float()).double()),1)
  scores=_NativeFilter.apply(z,lens)[:,:2]
  if y is None:return scores
  return scores,Interval.apply(z,lens,y) if self.k=='E3' else z.new_zeros(())

def gate():
 torch.manual_seed(42)
 net=Events('E3',5)
 e=torch.randn(7,5);q=torch.rand(7,dtype=torch.double);y=torch.tensor([1.,1.,0.,1.,0.,1.,0.],dtype=torch.double)
 with torch.no_grad():net.history.normal_()
 out,aux=net((e,(4,3)),q,y)
 assert torch.equal(out[:,0],q)
 torch.testing.assert_close(out,torch.cat([net((e[:4],(4,)),q[:4]),net((e[4:],(3,)),q[4:])]))
 terms={1:[],2:[]};values=[]
 for start,end in [(0,4),(4,7)]:
  p=w=0.;T=[]
  for i in range(start,end):
   m=e[start:i].mean(0) if i>start else torch.zeros_like(e[i])
   r,a=(torch.cat([net.rho(e[i]),net.eta(e[i])])+net.history@m).double().sigmoid()
   g=q[i];p,w=g+(1-g)*(p*(1-r)+w*a),(1-g)*(p*r+w*(1-a))
   values.append(p)
   T.append(torch.stack([1-(1-g)*r,(1-g)*r,g+(1-g)*a,(1-g)*(1-a)]).reshape(2,2))
  for i in range(start,end):
   if not y[start:i+1].any():continue
   for d in terms:
    if i+d>=end:continue
    mat=torch.eye(2,dtype=torch.double)
    for j in range(i+1,i+d+1):mat=mat@T[j-start]
    terms[d].append(-mat[1-int(y[i]),1-int(y[i+d])].log())
 ref=torch.stack([torch.stack(x).mean()for x in terms.values()]).mean()
 torch.testing.assert_close(aux,ref,atol=2e-6,rtol=2e-5)
 torch.testing.assert_close(out[:,1],torch.stack(values),atol=2e-6,rtol=2e-5)
 for u,v in zip(torch.autograd.grad(aux,tuple(net.parameters())),torch.autograd.grad(ref,tuple(net.parameters()))):torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
 print('INTERVAL_AND_HISTORY_PASS',flush=True)
if __name__=='__main__':gate()
