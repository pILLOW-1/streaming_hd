import torch,numpy as np
from torch import nn
from torch.nn import functional as F

from state_model import _NativeFilter,native_kernel,torch_filter

def prepare(rows,q=None):
 lens=np.array([l for z,ns in rows for l in ns]);ends=np.r_[0,np.cumsum(lens)]
 tr=np.r_[0,np.cumsum([len(ns)for z,ns in rows])]
 total=ends[-1]
 dev='cuda' if total<570000 else 'cpu'
 z=torch.empty((total,5120),device=dev,dtype=torch.bfloat16)
 for i,(x,ns) in enumerate(rows):
  z[ends[tr[i]]:ends[tr[i+1]]].copy_(x)
  rows[i]=None
 return z,lens,ends,tr,None

def block(rows,ids):
 z,lens,ends,tr,e=rows
 ix=np.concatenate([np.arange(tr[i],tr[i+1]) for i in ids])
 return z,lens[ix],ends[ix],np.diff(tr)[ids].tolist(),None

_buf=None
def gather(z,idx):
 global _buf
 if z.is_cuda:return z[torch.as_tensor(idx,device=z.device)]
 n=idx.size
 if _buf is None or _buf.size(0)<n:
  _buf=torch.empty((max(n,12288),z.shape[1]),dtype=z.dtype,pin_memory=True)
 out=_buf[:n]
 torch.index_select(z,0,torch.from_numpy(idx.reshape(-1)),out=out)
 return out.view(*idx.shape,z.shape[1]).cuda(non_blocking=False)
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.heads=nn.Linear(5120,3)
  self.qkv=nn.Linear(5120,192,bias=False)
  self.out=nn.Linear(64,5120,bias=False)
 def logits(self,b,y=None):
        z,lens,starts,splits,_=b
        cum=np.cumsum(lens)
        idx=np.arange(cum[-1])+np.repeat(starts-(cum-lens),lens)
        x=gather(z,idx).float()
        sizes=torch.as_tensor(lens,device=x.device,dtype=torch.long)
        start=sizes.cumsum(0)-sizes
        qkv=self.qkv(x)
        buckets={}
        for i,n in enumerate(lens):
            buckets.setdefault((int(n)-1).bit_length() if n<2048 else -int(n),[]).append(i)
        pieces=[];order=[]
        for group in buckets.values():
            rows=torch.as_tensor(group,device=x.device)
            width=max(lens[i] for i in group)
            j=torch.arange(width,device=x.device)[None,:]
            valid=j<sizes[rows,None]
            loc=(start[rows,None]+j).masked_fill(~valid,0)
            a,b,v=qkv[loc].unsqueeze(1).chunk(3,-1)
            mask=valid[:,None,None,:] if any(lens[i]!=width for i in group) else None
            context=F.scaled_dot_product_attention(a,b,v,attn_mask=mask).squeeze(1)
            w=valid[:,:,None].float()
            pieces.append((w*context).sum(1)/w.sum(1))
            order.extend(group)
        inverse=torch.as_tensor(np.argsort(order),device=x.device)
        e=self.out(torch.cat(pieces)[inverse])
        return self.heads(e).double()
 def forward(self,b,y=None):
  logits=self.logits(b,y)
  out=_NativeFilter.apply(logits,b[3])[:,:2]
  if y is not None:return out,F.binary_cross_entropy_with_logits(logits[:,0],y)
  return out

def gate():
 torch.set_num_threads(1)
 assert native_kernel() is not None
 torch.backends.mha.set_fastpath_enabled(False)
 x=torch.randn(8,3,device='cuda',dtype=torch.double,requires_grad=True)
 a=_NativeFilter.apply(x,[3,5]);b=torch_filter(x,[3,5]);torch.testing.assert_close(a,b)
 a[:,1].sum().backward();assert not x.grad[:,0].any() and x.grad[:,1:].abs().sum()>0
 print('GATE PASS',flush=True)

def verify():
 gate()
 a=Events('SelfAttnMean64').cuda().eval()
 x=torch.randn(12,5120,dtype=torch.bfloat16)
 rows=prepare([(x[:6],[1,2,3]),(x[6:],[4,2])])
 b=block(rows,[1,0])
 with torch.no_grad():
  ref=[]
  for h in torch.cat([x[6:],x[:6]]).cuda().float().split([4,2,1,2,3]):
   q,k,v=a.qkv(h).chunk(3,-1)
   ref.append(a.out(((q@k.T/8).softmax(-1)@v)).mean(0))
  torch.testing.assert_close(a.logits(b),a.heads(torch.stack(ref)).double(),atol=2e-5,rtol=2e-4)
 a(b)[:,1].sum().backward()
 assert not a.heads.weight.grad[0].any() and a.heads.weight.grad[1:].abs().sum(1).min()>0
 assert all(t.abs().sum()>0 for t in a.qkv.weight.grad.chunk(3))
 assert a.out.weight.grad.abs().sum()>0
 print('ISOLATED PASS',flush=True)
