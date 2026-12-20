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
import math
from torch import Tensor
from types import SimpleNamespace
class _StepEncoder(nn.Module):
    """Current-step attention with its query derived from the same step's mean.

    This module has no detector-history input. The frozen language-model token
    vectors themselves remain contextualized by the language-model prefix.
    """

    def __init__(self, config):
        super().__init__()
        self.state_dim = config.state_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.key_proj = nn.Linear(config.hidden_dim, config.state_dim)
        self.value_proj = nn.Linear(config.hidden_dim, config.state_dim)
        self.query_proj = nn.Linear(config.state_dim, config.state_dim)
        self.mean_proj = nn.Linear(config.hidden_dim, config.state_dim)
        # Keep Method 2's gate family, but remove its recurrent-state input.
        self.residual_gate = nn.Sequential(
            nn.Linear(config.state_dim * 2, config.state_dim),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(config.state_dim, 1),
        )
        self.output_proj = nn.Identity()
        self.norm = nn.LayerNorm(config.state_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, H: Tensor) -> Tensor:
        length = H.shape[0]
        mean = self.mean_proj(H.mean(0))
        K = self.key_proj(H).view(length, self.num_heads, self.head_dim)
        V = self.value_proj(H).view(length, self.num_heads, self.head_dim)
        Q = self.query_proj(mean).view(self.num_heads, self.head_dim)
        scores = (K * Q.unsqueeze(0)).sum(-1) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=0)
        attended = (weights.unsqueeze(-1) * V).sum(0).reshape(self.state_dim)
        attended = self.output_proj(attended)
        gamma = torch.sigmoid(
            self.residual_gate(torch.cat([mean, attended], -1))
        ).squeeze(-1)
        return self.norm(self.dropout(mean + gamma * attended))

class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.enc=_StepEncoder(SimpleNamespace(hidden_dim=5120,state_dim=128,num_heads=4,head_dim=32,dropout=.1))
  self.heads=nn.Linear(128,3)
 def logits(self,b,y=None):
  z,lens,start,sizes,_=b
  cum=np.cumsum(lens)
  idx=np.arange(cum[-1])+np.repeat(start-(cum-lens),lens)
  tok=gather(z,idx).float()
  lengths=torch.as_tensor(lens,device=tok.device,dtype=torch.long)
  ids=torch.repeat_interleave(torch.arange(len(lens),device=tok.device),lengths,output_size=tok.shape[0])
  def reduce(x,mode='sum'):return torch.segment_reduce(x,mode,lengths=lengths)
  a=self.enc
  mean=a.mean_proj(reduce(tok,'mean'))
  q=a.query_proj(mean).view(-1,4,32)
  k=a.key_proj(tok).view(-1,4,32)
  v=a.value_proj(tok).view(-1,4,32)
  score=(k*q[ids]).sum(-1)/math.sqrt(32)
  w=(score-reduce(score.detach(),'max')[ids]).exp()
  weights=w/reduce(w)[ids]
  att=reduce(weights.unsqueeze(-1)*v).reshape(-1,128)
  gate=a.residual_gate(torch.cat([mean,att],-1)).sigmoid()
  e=a.norm(a.dropout(mean+gate*att))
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
 a=Events('GatedPool128').cuda().eval()
 x=torch.randn(10,5120,dtype=torch.bfloat16)
 rows=prepare([(x[:6],[1,2,3]),(x[6:],[2,2])])
 b=block(rows,[1,0])
 with torch.no_grad():
  u=torch.cat([x[6:],x[:6]]).cuda().float()
  ref=torch.stack([a.enc(h) for h in u.split([2,2,1,2,3])])
  torch.testing.assert_close(a.logits(b),a.heads(ref).double(),atol=1e-5,rtol=1e-5)
 a(b)[:,1].sum().backward()
 assert not a.heads.weight.grad[0].any() and a.heads.weight.grad[1:].abs().sum(1).min()>0
 assert all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum()>0 for n,t in a.enc.named_parameters() if 'bias' not in n)
 print('ISOLATED PASS',flush=True)
