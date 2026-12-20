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
 pooled=[]
 for i,(x,ns) in enumerate(rows):
  z[ends[tr[i]]:ends[tr[i+1]]].copy_(x)
  rows[i]=None
  w=torch.cat([torch.linspace(0,1,n) for n in ns]).mul_(3).exp_()
  ws=torch.segment_reduce(w,'sum',lengths=torch.tensor(ns))
  v=torch.segment_reduce(x.float()*w[:,None],'sum',lengths=torch.tensor(ns))
  pooled.append(v/ws[:,None])
 return z,lens,ends,tr,torch.cat(pooled).cuda()

def block(rows,ids):
 z,lens,ends,tr,e=rows
 ix=np.concatenate([np.arange(tr[i],tr[i+1]) for i in ids])
 return z,lens[ix],ends[ix],np.diff(tr)[ids].tolist(),e[ix]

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
  def head():return nn.Sequential(nn.Linear(512,512),nn.Dropout(.1),nn.GELU(),nn.Linear(512,1))
  self.step=head()
  self.mode=k
  self.rho=nn.Linear(5120,1)
  self.eta=nn.Linear(5120,1)
  self.proj=nn.Linear(5120,512)
  self.enc=nn.TransformerEncoderLayer(512,16,2048,.1,'gelu',batch_first=True)
 def encode(self,tok,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   x=self.proj(tok)
   b,n,_=x.shape
   l=self.enc
   m=l.self_attn
   q,k,v=F.linear(x,m.in_proj_weight,m.in_proj_bias).view(b,n,3,16,32).permute(2,0,3,1,4).unbind()
   if self.mode!='E0':q=q*0;k=k*0
   valid=mask[:,None,None,:]
   if self.mode=='E1':valid=torch.eye(n,device=x.device,dtype=torch.bool)[None,None,:,:]
   y=F.scaled_dot_product_attention(q,k,v,attn_mask=valid,dropout_p=.1 if self.training else 0.)
   o=m.out_proj(y.transpose(1,2).reshape(b,n,512))
   u=l.norm1(x+l.dropout1(o))
   h=l.norm2(u+l.dropout2(l.linear2(l.dropout(l.activation(l.linear1(u))))))
  return (h.float()*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
 def logits(self,b,y=None):
  z,lens,start,sizes,e=b
  order=np.argsort(lens,kind='stable')
  vals=[];i=0;step_loss=0
  while i<len(order):
   j=i+1
   while j<len(order) and (j-i+1)*lens[order[j]]<=12288 and lens[order[j]]<=max(32,2*lens[order[i]]):j+=1
   idx=order[i:j];pos=np.arange(lens[idx[-1]])[None,:]
   mask=pos<lens[idx,None]
   tok=gather(z,np.where(mask,start[idx,None]+pos,0))
   msk=torch.as_tensor(mask,device='cuda')
   if y is not None and lens.sum()>80000:
    from torch.utils.checkpoint import checkpoint
    v=checkpoint(self.encode,tok,msk,use_reentrant=False)
   else:v=self.encode(tok,msk)
   vals.append(v);i=j
  h=torch.cat(vals)[np.argsort(order)]
  context=e.float()
  logits=torch.cat([self.step(h),self.rho(context),self.eta(context)],1).double()
  return logits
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
 z=torch.randn(9,5120,dtype=torch.bfloat16)
 p=prepare([(z,[2,3,4])])
 torch.testing.assert_close(p[-1][1].cpu(),(z[2:5].float()*torch.linspace(0,3,3).softmax(0)[:,None]).sum(0),rtol=1e-4,atol=1e-5)
 print('GATE PASS',flush=True)

def verify():
 gate()
 torch.backends.mha.set_fastpath_enabled(False)
 tok=torch.randn(2,5,5120,device='cuda',dtype=torch.bfloat16)
 mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],device='cuda',dtype=torch.bool)
 t=prepare([(torch.randn(9,5120,dtype=torch.bfloat16),[2,3,4])])
 for k in ['E0','E1','E2']:
  torch.manual_seed(42)
  a=Events(k).cuda().eval()
  with torch.no_grad():
   u=a.encode(tok,mask)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    x=a.proj(tok[:1,:3]);l=a.enc
    if k=='E0':ref=l(x)
    else:
     m=l.self_attn
     v=F.linear(x,m.in_proj_weight,m.in_proj_bias)[:,:,1024:]
     if k=='E2':v=v.mean(1,keepdim=True).expand_as(v)
     h=l.norm1(x+m.out_proj(v))
     ref=l.norm2(h+l.linear2(l.activation(l.linear1(h))))
   torch.testing.assert_close(u[0],ref.float().mean(1)[0],atol=.035,rtol=.02)
   torch.testing.assert_close(u[0],a.encode(tok,mask)[0])
  out,ls=a(block(t,[0]),torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
  out[:,1].sum().backward(retain_graph=True)
  assert all(x.grad is None or not x.grad.any() for layer in (a.step,a.proj,a.enc) for x in layer.parameters())
  assert all(layer.weight.grad.abs().sum()>0 for layer in (a.rho,a.eta))
  a.zero_grad(set_to_none=True);ls.backward()
  assert all(layer.weight.grad.abs().sum()>0 for layer in (a.step[-1],a.proj,a.enc.linear1))
  assert bool(a.enc.self_attn.in_proj_weight.grad[:1024].abs().sum()>0)==(k=='E0')
  assert all(x.grad is None or not x.grad.any() for layer in (a.rho,a.eta) for x in layer.parameters())
 print('ISOLATED PASS',flush=True)
