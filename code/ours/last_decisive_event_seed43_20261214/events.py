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

def prepare(rows,q):
 vals=[]
 for j in range(len(rows)):
  e=pool(rows,[j])
  prior=(e.cumsum(0)-e)/torch.arange(len(e),device=e.device).clamp_min(1)[:,None]
  vals.append((e,e-prior))
 assert sum(len(e) for e,_ in vals)==len(q)
 return vals

def block(rows,ids):
 x=[rows[i] for i in ids]
 lens=[len(e) for e,_ in x]
 e=torch.cat([a for a,_ in x])
 v=torch.cat([e,torch.cat([b for _,b in x])],dim=1)
 n=len(e);i=torch.arange(n,device=e.device)
 starts=torch.tensor(np.repeat(np.cumsum([0]+lens[:-1]),lens),device=e.device)
 lag=i[:,None]-i[None,:]
 mask=(lag<0)|(i[None,:]<starts[:,None])
 bucket=torch.floor(torch.log2(1.+lag.clamp_min(0))).long().clamp_max(19)
 return e,v,starts,mask,bucket

def targets(c,starts):
 # Column zero is the clean sentinel. Columns 2*j+1 and 2*j+2 are entry and recovery.
 i=torch.arange(len(c),device=c.device)
 prev=torch.where(i==starts,0.,c.roll(1))
 last=torch.where(c!=prev,i,-1).cummax(0).values
 return torch.where(last<starts,0,2*last+2-c.long())

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  self.sign=nn.Linear(10240 if k in ('E3','E4') else 5120,2)
  self.bias=nn.Parameter(torch.zeros(20,2))
  self.clean=nn.Parameter(torch.zeros(1))
  if k=='E4':
   self.query=nn.Linear(5120,16,bias=False)
   self.key=nn.Linear(10240,16,bias=False)

 def forward(self,b,q,labels=None):
  e,v,starts,mask,bucket=b
  z=self.sign(v if self.k in ('E3','E4') else e)[None,:,:]+self.bias[bucket]
  if self.k=='E4':
   z=z+((self.query(e)@self.key(v).T)/4.)[:,:,None]
  z=z.masked_fill(mask[:,:,None],-torch.inf)
  logits=torch.cat((self.clean.expand(len(e),1),z.flatten(1)),1)
  # Sum the positive event probabilities, keeping total mass bounded.
  prob=logits.softmax(1,dtype=torch.float64)
  carry=prob[:,1::2].sum(1).clamp(0,1)
  q=q.detach().double()
  pred=torch.stack((q,q+(1-q)*carry),1)
  if labels is None:return pred
  aux=logits.new_zeros(())
  if self.k!='E1':
   y,c=labels
   keep=(1-y).float()
   aux=(F.cross_entropy(logits,targets(c,starts),reduction='none')*keep).sum()/keep.sum().clamp_min(1)
  return pred,aux

def gate():
 torch.manual_seed(42)
 e=torch.randn(7,5120,device='cuda')
 q=torch.rand(7,device='cuda',requires_grad=True)
 y=torch.tensor([0,1,0,0,0,0,0],device='cuda',dtype=torch.double)
 c=torch.tensor([0,1,1,0,1,0,0],device='cuda',dtype=torch.double)
 rows=[(e[:5],e[:5]),(e[5:],e[5:])]
 b=block(rows,[0,1])
 assert targets(c,b[2]).tolist()==[0,3,3,8,9,0,0]
 for k in ['E1','E2','E3','E4']:
  net=Events(k).cuda()
  z,a=net(b,q,(y,c))
  assert torch.all(z[:,0]<=z[:,1]) and torch.all(z<=1)
  torch.testing.assert_close(z[5:],net(block(rows,[1]),q[5:]),atol=1e-5,rtol=1e-5)
  torch.testing.assert_close(z[:3],net(block([(e[:3],e[:3])],[0]),q[:3]),atol=1e-5,rtol=1e-5)
  (marginal_bce(z,y,c)+.1*a).backward()
  assert q.grad is None and all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
 print('GATE PASS',flush=True)
