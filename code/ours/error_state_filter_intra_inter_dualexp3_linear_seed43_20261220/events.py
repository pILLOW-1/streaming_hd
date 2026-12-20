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
  def head():return nn.Linear(512,1)
  self.step=head()
  self.rho=head()
  self.eta=head()
  self.proj=nn.Linear(5120,512)
  self.enc=nn.TransformerEncoderLayer(512,16,2048,.1,'gelu',batch_first=True)
  self.history=nn.ModuleDict(dict(proj=nn.Linear(5120,512),qkv=nn.Linear(512,1536),
      out=nn.Linear(512,512),ln1=nn.LayerNorm(512),ln2=nn.LayerNorm(512),
      drop=nn.Dropout(.1),ff=nn.Sequential(nn.Linear(512,2048),nn.GELU(),nn.Dropout(.1),nn.Linear(2048,512))))
 def cross(self,tok,lengths):
  h=self.history
  with torch.autocast('cuda',dtype=torch.bfloat16):
   x=h['proj'](tok)
   q,k,v=h['qkv'](x).reshape(len(x),3,16,32).permute(1,2,0,3).unbind()
   blocks=[];offset=0
   for n in lengths:
    if offset:
     y=F.scaled_dot_product_attention(q[None,:,offset:offset+n],k[None,:,:offset],v[None,:,:offset],dropout_p=.1 if self.training else 0.)
     blocks.append(y[0].transpose(0,1).reshape(n,512))
    else:blocks.append(x.new_zeros(n,512))
    offset+=n
   assert offset==len(tok)
   z=h['ln1'](x+h['drop'](h['out'](torch.cat(blocks))))
   z=h['ln2'](z+h['drop'](h['ff'](z)))
  sizes=torch.tensor(lengths,device=x.device)
  idx=torch.repeat_interleave(torch.arange(len(lengths),device=x.device),sizes,output_size=len(x))
  pos=torch.arange(len(x),device=x.device)-(sizes.cumsum(0)-sizes)[idx]
  weights=(3.0*pos/(sizes[idx]-1).clamp_min(1)).exp()
  denom=torch.segment_reduce(weights,'sum',lengths=sizes)
  return torch.segment_reduce(z.float()*weights[:,None],'sum',lengths=sizes)/denom[:,None]
 def encode(self,tok,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.enc(self.proj(tok),src_key_padding_mask=~mask)
  scores=3.0*torch.arange(mask.size(1),device=h.device)/(mask.sum(1,keepdim=True)-1).clamp_min(1)
  w=scores.masked_fill(~mask,float('-inf')).softmax(1)
  return (h.float()*w[:,:,None]).sum(1)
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
  seq=[];i=0
  for count in sizes:
   lengths=lens[i:i+count].tolist()
   off=int(start[i]);end=off+sum(lengths)
   assert end==start[i+count-1]+lens[i+count-1]
   tokens=z[off:end].cuda(non_blocking=z.is_pinned())
   if self.training and lens.sum()>80000:
    from torch.utils.checkpoint import checkpoint
    seq.append(checkpoint(self.cross,tokens,lengths,use_reentrant=False))
   else:seq.append(self.cross(tokens,lengths))
   i+=count
  context=torch.cat(seq)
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
 tok=torch.randn(2,5,5120,device='cuda',dtype=torch.bfloat16)
 mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],device='cuda',dtype=torch.bool)
 a=Events('DualExp3Linear').cuda().eval()
 with torch.no_grad():
  u=a.encode(tok,mask)
  tok[1].zero_();tok[0,3:]=1
  torch.testing.assert_close(u[0],a.encode(tok,mask)[0])
 t=prepare([(torch.randn(9,5120,dtype=torch.bfloat16),[2,3,4])])
 out=a(block(t,[0]))
 out[:,1].sum().backward()
 assert all(x.grad is None or not x.grad.any() for layer in (a.step,a.proj,a.enc) for x in layer.parameters())
 assert all(layer.weight.grad.abs().sum()>0 for layer in (a.rho,a.eta))
 assert a.history['qkv'].weight.grad.abs().sum()>0
 a.zero_grad(set_to_none=True)
 _,ls=a(block(t,[0]),torch.tensor([0.,1.,0.],device='cuda',dtype=torch.double))
 ls.backward()
 assert all(layer.weight.grad.abs().sum()>0 for layer in (a.step,a.proj,a.enc.linear1))
 assert all(x.grad is None or not x.grad.any() for layer in (a.rho,a.eta) for x in layer.parameters())
 assert all(x.grad is None or not x.grad.any() for x in a.history.parameters())
 with torch.no_grad():
  orig=a.cross(tok[0],[2,2,1])
  changed=tok[0].clone();changed[-1].add_(3)
  torch.testing.assert_close(orig[:2],a.cross(changed,[2,2,1])[:2])
  changed[:2].zero_()
  assert not torch.allclose(orig[1],a.cross(changed,[2,2,1])[1])
 print('ISOLATED PASS',flush=True)
