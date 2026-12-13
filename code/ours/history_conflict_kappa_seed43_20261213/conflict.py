import numpy as np
import torch
import torch.nn.functional as F

def history(y,c,lengths):
 y,c=np.asarray(y,bool),np.asarray(c,bool)
 assert np.all(~y|c) and sum(lengths)==len(y)
 start=np.r_[0,np.cumsum(lengths)[:-1]]
 group=np.repeat(np.arange(len(lengths)),lengths)
 t=np.arange(len(y))-start[group]
 def prior(a):
  h=np.r_[0,np.cumsum(a)]
  return h[:-1]-h[start[group]]
 return np.stack([y,c,prior(y),prior(c),t,group],1)

def pairs(rows,kind,step=False):
 y,c,d,l,t,g=rows.T
 pos=np.flatnonzero(y if step else (1-y)*c)
 neg=np.flatnonzero((1-y)*c if step else (1-c)*(l>0))
 if not len(pos) or not len(neg):return None
 # Equal mass per ordered trajectory pair. Prefer different trajectories.
 i=pos[:,None];j=neg[None,:]
 keep=abs(t[i]-t[j])<=np.maximum(2,np.minimum(t[i],t[j])//4)
 if kind==2:keep&=(d[i]==d[j])&(l[i]==l[j])
 if kind>=3:keep&=(d[i]<=d[j])&(l[i]<=l[j])&((d[i]<d[j])|(l[i]<l[j]))
 a,b=np.nonzero(keep)
 if not len(a):return None
 a,b=pos[a],neg[b]
 cross=g[a]!=g[b]
 if cross.any():a,b=a[cross],b[cross]
 code=g[a]*(g.max()+1)+g[b]
 _,inv,n=np.unique(code,return_inverse=True,return_counts=True)
 weight=1./(len(n)*n[inv])
 return a,b,weight,int(cross.any())

def rank(s,pair):
 if pair is None:return s.new_zeros(())
 i,j,w,_=pair
 # Gather repeated endpoints on CPU for deterministic backward.
 x=s.to('cpu',torch.float64).clamp(1e-7,1-1e-7).logit()
 return (F.softplus(x[j]-x[i])*torch.from_numpy(w)).sum().to(s)

def auxiliary(pred,rows,arm,stats):
 kind=int(arm[-1])
 q,p,rho,eta=pred.T
 starts=np.flatnonzero(rows[:,4]==0)
 z=q.detach().double().cpu()
 # Total post-error mass is 1 - product(1-q). Reset at every trajectory.
 pieces=z.split(np.diff(np.r_[starts,len(rows)]).tolist())
 mass=torch.cat([1-torch.cumprod(1-v,0) for v in pieces]).to(p)
 mask=torch.as_tensor(rows[:,4]!=0,device=p.device)
 prev=p.roll(1)*mask
 rec=(mass-p).roll(1)*mask
 k=prev*(1-rho)+rec*eta
 def term(v,task):
  pair=pairs(rows,kind,task=='Step')
  if pair is not None:
   stat=stats[task];stat[0]+=1;stat[1]+=len(pair[0]);stat[2]+=pair[3]
  return rank(v,pair)
 loss=.3*term(k,'Prefix')
 if kind==4:loss=loss+.1*term(q,'Step')
 return loss

def check():
 y=[1,0,0,0,1,0,0,0,1,0,0,0];c=[1,1,0,0,1,1,1,0,1,0,0,0]
 h=history(y,c,[4,4,4])
 assert not h[::4,2:4].any()
 for kind in (1,2,3):
  pp=pairs(h,kind)
  assert pp is not None and abs(pp[2].sum()-1)<1e-8
  i,j=pp[:2];assert np.all(h[i,5]!=h[j,5]) and np.all(h[j,3]>0)
  if kind==3:assert np.all(h[i,3]<h[j,3])
 from state_model import torch_filter,_NativeFilter,native_kernel
 assert native_kernel() is not None
 l=torch.linspace(-1,1,36,dtype=torch.double).reshape(-1,3).requires_grad_()
 for arm in ['E1','E2','E3','E4']:
  grads=[]
  for fn in (torch_filter,_NativeFilter.apply):
   v=fn(l,(4,4,4));stat={'Step':[0]*3,'Prefix':[0]*3}
   loss=auxiliary(v,h,arm,stat)
   grad=torch.autograd.grad(loss,l)[0];grads.append(grad)
   assert grad[:,1:].abs().sum()>0 and (bool(grad[:,0].abs().sum()>0)==(arm=='E4'))
  assert torch.allclose(*grads,atol=1e-9)
 print('PAIR_GRADIENT_PASS',flush=True)
