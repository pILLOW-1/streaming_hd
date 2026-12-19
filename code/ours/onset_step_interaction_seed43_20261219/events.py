import ctypes
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import state_model as sm
from state_model import StateModel, _NativeFilter

# Detached historical weights. A = weighted EMA, B = weighted pre-onset mean.
sm._SOURCE += r"""
#include <vector>
extern "C" void interaction(int n,int d,const long long *lens,const float *x,
 const float *mean,const float *z,const float *u,float *cross,float *delta){
 for(int b=0,i=0;b<n;++b){
  std::vector<float> A(d),B(d),prev(d);
  double mass=0;
  for(int t=0;t<lens[b];++t,++i){
   auto row=x+i*d;
   double logit=z[i];
   for(int j=0;j<d;++j){
    cross[i*d+j]=row[j]*prev[j];
    logit+=u[j]*cross[i*d+j];
   }
   double h=t==0?0:sigmoid(logit);
   for(int j=0;j<d;++j){
    double cur=.75*A[j]+.25*mass*row[j];
    delta[i*d+j]=prev[j]=cur-B[j];
    A[j]=(1-h)*cur+h*row[j];
    B[j]=(1-h)*B[j]+h*mean[i*d+j];
   }
   mass+=h*(1-mass);
  }
 }
}
"""

def prepare(rows,q=None):
 out=[]
 for x in rows:
  m=torch.zeros_like(x)
  m[1:]=x[:-1].cumsum(0)/torch.arange(1,len(x),device=x.device)[:,None]
  out.append((x,m))
 return out

def block(rows,ids):
 pairs=[rows[i] for i in ids]
 x,m=[torch.cat(v) for v in zip(*pairs)]
 return x,m,tuple(len(a) for a,_ in pairs)

@torch.no_grad()
def features(x,m,z,u,l):
 assert x.shape==m.shape and x.shape==(sum(l),u.numel()) and z.shape==(sum(l),1)
 arrays=[v.detach().cpu().float().contiguous().numpy() for v in (x,m,z,u)]
 a,b=np.empty_like(arrays[0]),np.empty_like(arrays[0])
 lens=np.asarray(l,dtype=np.int64)
 f=sm.native_kernel().interaction
 f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*7
 f.restype=None
 f(len(l),x.shape[1],*[v.ctypes.data for v in (lens,*arrays,a,b)])
 return torch.from_numpy(a).to(x),torch.from_numpy(b).to(x)

class Events(nn.Module):
 def __init__(self,k,width=5120):
  super().__init__()
  assert k in ('E1','E3')
  self.net=StateModel(width)
  self.u=nn.Parameter(torch.zeros(1,width))
  if k=='E3':
   self.history=nn.Parameter(torch.zeros(2,width*2))
 def forward(self,b,q=None):
  x,m,l=b
  z=self.net.step(x)
  cross,d=features(x,m,z,self.u,l)
  z=z+F.linear(cross,self.u)
  a=torch.cat([self.net.recovery(x),self.net.reentry(x)],1)
  if hasattr(self,'history'):
   a=a+F.linear(torch.cat([m,d],1),self.history)
  return _NativeFilter.apply(torch.cat([z,a],1),l)[:,:2]

def gate():
 torch.manual_seed(42)
 rows=[torch.randn(i,8) for i in [1,3,23,5]]
 x,m,l=block(prepare(rows),range(4))
 for k in ('E1','E3'):
  net=Events(k,8)
  torch.testing.assert_close(net((x,m,l)),net.net.forward_batch(x,l).to(x))
  net.u.data.normal_(0,.2)
  z=net.net.step(x)
  a,d=features(x,m,z,net.u,l)
  for X,M,Z,A,D in zip(*(v.split(l) for v in (x,m,z,a,d))):
   qs=[]
   prev=torch.zeros(8)
   for t in range(len(X)):
    torch.testing.assert_close(A[t],X[t]*prev)
    cur=torch.zeros(8)
    for j in range(1,t):
     ema=X[j]
     for y in X[j+1:t+1]: ema=.75*ema+.25*y
     cur+=qs[j]*np.prod([1-v for v in qs[j+1:]])*(ema-M[j])
    torch.testing.assert_close(cur,D[t],atol=2e-6,rtol=2e-5)
    qs.append(float((Z[t]+net.u@(prev*X[t])).detach().sigmoid().item()))
    prev=cur
  net((x,m,l))[:,1].sum().backward()
  assert net.u.grad.abs().max()==0 and net.net.step.weight.grad.abs().max()==0
 print('GATE PASS',flush=True)
