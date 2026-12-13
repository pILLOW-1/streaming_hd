from base import *
from state_model import _NativeFilter,torch_filter
from torch import nn
import torch.nn.functional as F

def reduce(x,n):return torch.segment_reduce(x,'sum',lengths=n)
def pool(rows,ids):
 data=[rows[j] for j in ids];lengths=[len(a[1]) for a in data]
 sizes=[int(n) for _,arr in data for n in arr]
 raw=torch.from_numpy(np.concatenate([x[0] for x in data]).view(np.int16)).view(torch.bfloat16).cuda().float()
 n=torch.tensor(sizes,device='cuda')
 ix=torch.repeat_interleave(torch.arange(len(n),device='cuda'),n,output_size=len(raw))
 pos=3*(torch.arange(len(raw),device='cuda')-(n.cumsum(0)-n)[ix])/(n[ix]-1).clamp_min(1)
 w=pos.exp();w=w/reduce(w,n)[ix]
 e=reduce(raw*w[:,None],n)
 return e

def contrasts(e,q):
 # Predict before writing this step. The first row has no prior reference.
 x=e.cpu().numpy();prob=q.detach().cpu().numpy().astype('f')
 out=np.zeros((len(x),4,x.shape[1]),dtype='f')
 mean=x[0].copy()
 anchor=np.zeros((2,x.shape[1]),dtype='f')
 recent=np.zeros_like(anchor);mass=np.zeros((2,1),dtype='f')
 for t in range(1,len(x)):
  out[t,0]=mean
  out[t,1]=mass[0]*x[t]-anchor[0]
  out[t,2:]=recent-anchor
  hazard=np.array([[prob[t]],[.1]],dtype='f')
  anchor+=hazard*(mean-anchor)
  recent=(1-hazard)*(.75*recent+.25*mass*x[t])+hazard*x[t]
  mass+=hazard*(1-mass)
  mean+=(x[t]-mean)/(t+1)
 assert np.isfinite(out).all()
 return e,torch.from_numpy(out).to(device=e.device,dtype=torch.float16)

def prepare(rows,q):
 assert torch.isfinite(q).all() and q.min()>=0 and q.max()<=1
 vals=[];i=0
 for j in range(len(rows)):
  e=rows[j];vals.append(contrasts(e,q[i:i+len(e)]));i+=len(e)
 assert i==len(q)
 return vals

def block(rows,ids):
 x=[rows[i]for i in ids]
 return torch.cat([a for a,h in x]),torch.cat([h for a,h in x]).float(),[len(a)for a,h in x]

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  h=StateModel(5120);self.r=h.recovery;self.b=h.reentry
  self.idx=[0,2] if k.startswith("O") else {'H1':[1],'H2':[2],'H3':[0,2],'H4':[0,3]}[k]
  self.u=nn.Parameter(torch.zeros(2,5120*len(self.idx)))
 def logits(self,b):
  e,h,_=b
  z=F.linear(e,torch.cat([self.r.weight,self.b.weight]),torch.cat([self.r.bias,self.b.bias]))
  return z+F.linear(h[:,self.idx].flatten(1),self.u)
 def forward(self,b,q):
  z=self.logits(b);q=q.detach()
  logits=torch.cat([torch.logit(q.double().clamp(1e-15,1-1e-15))[:,None],z.double()],1)
  self.continue_prob=1-(1-q)*z[:,0].double().sigmoid()
  p=_NativeFilter.apply(logits,b[-1])[:,1]
  return torch.stack([q.double(),torch.maximum(p,q.double())],1)
def gate():
 torch.manual_seed(0)
 e=torch.randn(4,5120,device='cuda')
 q=torch.tensor([.1,1.,0.,.1],device='cuda',requires_grad=True)
 row=contrasts(e,q);b=block([row,row],[0,1])
 assert b[1][[0,4]].abs().max()==0 and b[1][1,1:].abs().max()==0
 for i,y in [(1,e[2]-e[0]),(2,e[1]-e[0]),(3,.1*(e[1]-e[0]))]:
  torch.testing.assert_close(b[1][2,i],y,atol=.003,rtol=.001)
 torch.testing.assert_close(b[1][3,2],.75*e[1]+.25*e[2]-e[0],atol=.003,rtol=.001)
 q2=q.clamp(.01,.99).repeat(2)
 for k in ['H1','H2','H3','H4']:
  torch.manual_seed(42);a=Events(k).cuda()
  out=a(b,q2)
  if k=='H1':ref=out.detach()
  torch.testing.assert_close(out,ref)
  a.u.data.normal_(0,.001)
  alt=torch_filter(torch.cat([torch.logit(q2.detach().double())[:,None],a.logits(b).double()],1),[4,4])[:,1]
  real=a(b,q2)[:,1];torch.testing.assert_close(real,alt)
  for x,y in zip(*[torch.autograd.grad(z.sum(),tuple(a.parameters()))for z in (alt,real)]):torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
  assert q.grad is None
 print('PASS gates',flush=True)
