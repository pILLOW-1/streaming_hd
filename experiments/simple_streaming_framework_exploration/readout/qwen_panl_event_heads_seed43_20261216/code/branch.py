import torch,triton,math
import torch.nn.functional as F
import triton.language as tl
from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
@triton.jit
def scan(Q,K,V,G,B,O,Keep,T,H:tl.constexpr,D:tl.constexpr,VW:tl.constexpr):
    h=tl.program_id(0)
    u=tl.arange(0,D)
    v=tl.program_id(1)*VW+tl.arange(0,VW)
    state=tl.full([VW,D],0.,tl.float32)
    for t in range(T):
        i=t*H+h
        q=tl.load(Q+i*D+u).to(tl.float32)
        k=tl.load(K+i*D+u).to(tl.float32)
        y=tl.load(V+i*D+v).to(tl.float32)
        g=tl.exp(tl.load(G+i).to(tl.float32))
        b=tl.load(B+i).to(tl.float32)
        keep=tl.load(Keep+t)
        k=k*tl.rsqrt(tl.sum(k*k,0)+1e-6)
        q=q*tl.rsqrt(tl.sum(q*q,0)+1e-6)*0.08838834764831845
        prev=state*g
        delta=(y-tl.sum(prev*k[None,:],1))*b
        nxt=prev+delta[:,None]*k[None,:]
        tl.store(O+i*D+v,tl.sum(nxt*q[None,:],1))
        state=tl.where(keep!=0,nxt,state)

class Branch:
 def __init__(self,net):
  self.net=net
  for layer in net.layers:
   if hasattr(layer,'linear_attn'):
    a=layer.linear_attn
    a.causal_conv1d_fn=self.conv
    a.chunk_gated_delta_rule=self.gdn
   else:
    a=layer.self_attn
    a.forward=lambda *args,_m=a,**kw:self.attn(_m,*args,**kw)
 def conv(self,x,weight,bias,**kw):
  assert bias is None
  # Interleaved virtual positions read the same causal convolution window.
  y=x*weight[None,:,-1:]
  for j,ix in enumerate(self.back):
   y.addcmul_(F.pad(x,(1,0)).index_select(2,ix),weight[None,:,j:j+1])
  return F.silu(y)
 def gdn(self,q,k,v,g,beta,**kw):
  _,t,h,d=v.shape
  assert q.shape==v.shape and d==128
  out=torch.empty_like(v.contiguous())
  scan[(h,16)](q.contiguous(),k.contiguous(),v.contiguous(),g.contiguous(),beta.contiguous(),out,self.keep,t,h,128,8,num_warps=2)
  return out,None
 def attn(self,m,hidden_states,position_embeddings,**kw):
  x=hidden_states;d=m.head_dim
  q,gate=m.q_proj(x).view(1,x.shape[1],-1,2*d).chunk(2,-1)
  q=m.q_norm(q).transpose(1,2)
  k=m.k_norm(m.k_proj(x).view(1,x.shape[1],-1,d)).transpose(1,2)
  v=m.v_proj(x).view(1,x.shape[1],-1,d).transpose(1,2)
  q,k=mod.apply_rotary_pos_emb(q,k,*position_embeddings)
  out=torch.empty_like(q)
  sel=lambda z:z.index_select(2,self.native)
  out.index_copy_(2,self.native,F.scaled_dot_product_attention(sel(q),sel(k),sel(v),is_causal=True,enable_gqa=True))
  # query attends original keys before its endpoint and its own key
  for ix,mask in self.masks:
   a=F.scaled_dot_product_attention(q.index_select(2,ix),k,v,attn_mask=mask,enable_gqa=True)
   out.index_copy_(2,ix,a)
  return m.o_proj((out.transpose(1,2)*gate.sigmoid()).reshape(1,x.shape[1],-1)),None
 def forward(self,tokens,ends,nl,depth):
  n=len(tokens);t=n+len(ends)
  virtual=torch.tensor(ends,device='cuda')+torch.arange(len(ends),device='cuda')
  self.keep=torch.ones(t,dtype=torch.int32,device='cuda');self.keep[virtual]=0
  self.native=torch.where(self.keep.bool())[0]
  pos=self.keep.cumsum(0)-self.keep
  self.back=[F.pad(self.native+1,(3,0)).index_select(0,pos+j) for j in range(3)]
  seq=torch.full((t,),nl,device='cuda',dtype=torch.long)
  seq[self.native]=torch.tensor(tokens,device='cuda')
  self.masks=[]
  cols=torch.arange(t,device='cuda')
  for ix in virtual.split(128):
   allowed=((cols[None,:]<ix[:,None])&self.keep.bool()[None,:])|(cols[None,:]==ix[:,None])
   self.masks.append((ix,allowed))
  x=self.net.embed_tokens(seq[None])
  rot=self.net.rotary_emb(x,pos.view(1,1,-1).expand(3,1,-1))
  for l in self.net.layers[:depth]:
   x=l(x,position_embeddings=rot,attention_mask=None,position_ids=pos[None],past_key_values=None,use_cache=False)
  return x[0,self.native],x[0,virtual]
