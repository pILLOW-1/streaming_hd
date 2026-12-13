import ctypes,subprocess,os
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from state_model import StateModel
so='/tmp/ecr%d.so'%os.getpid()
subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared',str(Path(__file__).with_name('scan.cpp')),'-o',so],check=True)
scan=ctypes.CDLL(so).scan
scan.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*13
scan.restype=None
def native(L,V,K,T,S,B,G=None):
 a=[x.detach().contiguous().cpu() for x in [L,V,K,T]]
 assert all(x.dtype==torch.float32 for x in a) and T.shape==(2,128) and V.shape==(len(L),32) and K.shape==(int(B[-1]),32) and L.shape[1]==3
 out=torch.empty(len(L),4);mem=torch.empty(len(L),33)
 grad=[torch.zeros_like(x) for x in a]
 g=G.contiguous().cpu() if G is not None else None
 scan(len(L),S.ctypes.data,B.ctypes.data,*[x.data_ptr() for x in a+[out,mem]],g.data_ptr() if g is not None else None,*[x.data_ptr() for x in grad])
 return (out.to(L.device),mem) if g is None else tuple(x.to(L.device) for x in grad)
class Filter(torch.autograd.Function):
 @staticmethod
 def forward(ctx,L,V,K,T,S,B):
  ctx.args=S,B
  ctx.save_for_backward(L,V,K,T)
  o,m=native(L,V,K,T,S,B);ctx.mark_non_differentiable(m)
  return o,m
 @staticmethod
 def backward(ctx,g,gm):
  return (*native(*ctx.saved_tensors,*ctx.args,g),None,None)
def layout(lengths,sizes):
 s=np.zeros(sum(lengths),np.int32);s[np.cumsum([0]+lengths[:-1])]=1
 b=np.cumsum([0]+sizes,dtype=np.int32)
 assert len(b)==len(s)+1
 return s,b
def phi(m,z):return torch.cat([m,z,m*z,abs(m-z)],-1)
def check():
 torch.manual_seed(130)
 for mode in [0,1]:
  sizes=[3,2,4,3,1,2] if mode else [0]*6
  S,B=layout([4,2],sizes)
  L,V,K,T=[torch.randn(*s).requires_grad_() for s in [(6,3),(6,32),(sum(sizes),32),(2,128)]]
  K=F.normalize(K,dim=1);V=F.normalize(V,dim=1);T=T*.1
  o,_=Filter.apply(L,V,K,T,S,B);ref=[]
  for i in range(6):
   if S[i]:p=w=L.new_zeros(());u=v=V.new_zeros(32)
   k=K[B[i]:B[i+1]]
   def score(x,t):
    z=((k@x*5).softmax(0)@k) if mode else V[i]
    return phi(x,z)@t
   a=score(u,T[0]);q=L[i,0].sigmoid();r=(L[i,1]+a).sigmoid();e=(L[i,2]+score(v,T[1])).sigmoid()
   h=q.detach();A=(1-h)*p*(1-r);C=(1-h)*p*r;D=(1-h)*w*(1-e);E=(1-h)*w*e
   p=h+A+E;w=C+D
   u,v=(h*V[i]+A*u+E*v)/(p+1e-8),(C*u+D*v)/(w+1e-8)
   ref.append(torch.stack([q,p,r,a]))
  ref=torch.stack(ref);torch.testing.assert_close(o,ref,atol=2e-6,rtol=2e-5)
  g=torch.randn_like(o)
  for x,y in zip(*[torch.autograd.grad((pred*g).sum(),[L,V,K,T],allow_unused=True) for pred in [o,ref]]):
   if y is not None:torch.testing.assert_close(x,y,atol=3e-5,rtol=2e-4)
 print('Forward, gradient, stop and trajectory boundary checks passed',flush=True)
def block(rows,ids):
 data=[rows[i] for i in ids]
 lengths=[len(x[1])for x in data];sizes=[int(n)for _,s in data for n in s]
 raw=torch.from_numpy(np.concatenate([x[0] for x in data]).view(np.int16)).view(torch.bfloat16).cuda()
 s,b=layout(lengths,sizes)
 n=torch.as_tensor(sizes,device='cuda');ix=torch.repeat_interleave(torch.arange(len(n),device='cuda'),n,output_size=len(raw))
 pos=3*(torch.arange(len(raw),device='cuda')-(n.cumsum(0)-n)[ix])/(n[ix]-1).clamp_min(1)
 weights=pos.exp();weights=weights/torch.segment_reduce(weights,'sum',lengths=n)[ix]
 e=torch.segment_reduce(raw.float()*weights[:,None],'sum',lengths=n)
 return raw,e,n,ix,pos,s,b
class Model(StateModel):
 def __init__(self,arm):
  super().__init__(5120);self.arm=arm;self.P=nn.Linear(5120,32,bias=False);self.rel=nn.Parameter(torch.zeros(2,128))
 def run(self,batch,mask=None,donor=None):
  raw,e,n,ix,pos,s,b=batch
  L=torch.cat([h(e) for h in (self.step,self.recovery,self.reentry)],1)
  K=F.normalize(self.P(raw.float()),dim=1) if self.arm>1 else e.new_empty(0,32)
  if self.arm<3:V=F.normalize(self.P(e),dim=1)
  else:
   with torch.no_grad():
    z=pos+F.linear(raw.float(),self.step.weight).flatten()
    z=(z-torch.segment_reduce(z,'max',lengths=n)[ix]).exp()
    z=z/torch.segment_reduce(z,'sum',lengths=n)[ix]
   V=torch.segment_reduce(z[:,None]*K,'sum',lengths=n)
  o,m=Filter.apply(L,V,K,self.rel,s,b if self.arm>1 else np.zeros_like(b))
  aux=0.;bank=None
  if self.arm==4 and mask is not None:
   age=np.arange(len(s))-np.maximum.accumulate(np.arange(len(s))*s)
   valid=np.flatnonzero(age>0)
   if len(valid):
    bank=(np.log1p(age[valid]),m[valid].numpy())
   if donor is not None and len(mask):
    a,mem=donor
    cost=abs(np.log1p(age[mask,None])-a)+3*abs(m[mask,:1].numpy()-mem[:,0])
    neg=torch.as_tensor(mem[cost.argmin(1),1:],device=e.device)
    idx=torch.as_tensor(mask,device=e.device)
    sz=n[idx];indices=torch.as_tensor(np.concatenate([np.arange(b[j],b[j+1])for j in mask]),device=e.device)
    row=torch.repeat_interleave(torch.arange(len(idx),device=e.device),sz,output_size=len(indices))
    x=K[indices];v=(x*neg[row]).sum(1)*5
    v=(v-torch.segment_reduce(v,'max',lengths=sz)[row]).exp()
    z=torch.segment_reduce(x*v[:,None],'sum',lengths=sz)/torch.segment_reduce(v,'sum',lengths=sz)[:,None]
    aux=F.softplus(phi(neg,z)@self.rel[0]-o[idx,3]).mean()
  return o,aux,bank
