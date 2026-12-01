"""Exact scalar readouts of adapted-token pooling; frozen indexed BF16 inputs."""
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

class FrozenIndexedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bank,index,weight):
        ctx.save_for_backward(bank,index,weight);out=torch.empty((len(index),len(weight)),device=bank.device,dtype=torch.float32)
        for first in range(0,len(index),4096):
            last=min(first+4096,len(index));out[first:last]=bank[index[first:last]].float()@weight.t()
        return out
    @staticmethod
    def backward(ctx,grad):
        bank,index,weight=ctx.saved_tensors;dw=torch.zeros_like(weight)
        for first in range(0,len(index),4096):
            last=min(first+4096,len(index));dw+=grad[first:last].t()@bank[index[first:last]].float()
        return None,None,dw

@triton.jit
def pool_fwd(V,RANGES,OUT,LSE,B:tl.constexpr):
    q=tl.program_id(0);begin=tl.load(RANGES+q*3);end=tl.load(RANGES+q*3+1);head=tl.load(RANGES+q*3+2)
    maximum=-float('inf');den=0.;num=0.
    for first in range(begin,end,B):
        j=first+tl.arange(0,B);valid=j<end
        value=tl.load(V+j*4+head,valid,0);content=tl.load(V+j*4+2+head,valid,0)
        fixed=tl.where(head==0,3.*(j-begin)/tl.maximum(end-begin-1,1),.003*(j-end+1))
        score=tl.where(valid,content+fixed,-float('inf'));newmax=tl.maximum(maximum,tl.max(score,0));scale=tl.exp(maximum-newmax);p=tl.exp(score-newmax);num=num*scale+tl.sum(p*value,0);den=den*scale+tl.sum(p,0);maximum=newmax
    tl.store(OUT+q,num/den);tl.store(LSE+q,maximum+tl.log(den))

@triton.jit
def pool_bwd(V,RANGES,TQ,OUT,LSE,G,DV,N,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B);valid=j<N
    qb=tl.load(TQ+j*2,valid,0);qe=tl.load(TQ+j*2+1,valid,0);start=tl.min(tl.where(valid,qb,2147483647),0);stop=tl.max(qe,0)
    v0=tl.load(V+j*4,valid,0);v1=tl.load(V+j*4+1,valid,0);s0=tl.load(V+j*4+2,valid,0);s1=tl.load(V+j*4+3,valid,0)
    a0=tl.full((B,),0.,tl.float32);a1=tl.full((B,),0.,tl.float32);b0=tl.full((B,),0.,tl.float32);b1=tl.full((B,),0.,tl.float32)
    for q in range(start,stop):
        begin=tl.load(RANGES+q*3);end=tl.load(RANGES+q*3+1);head=tl.load(RANGES+q*3+2);mask=valid&(q>=qb)&(q<qe)&(j>=begin)&(j<end)
        value=tl.where(head==0,v0,v1);content=tl.where(head==0,s0,s1);fixed=tl.where(head==0,3.*(j-begin)/tl.maximum(end-begin-1,1),.003*(j-end+1));z=tl.load(LSE+q);out=tl.load(OUT+q);g=tl.load(G+q);p=tl.where(mask,tl.exp(content+fixed-z),0.);dv=g*p;ds=dv*(value-out)
        a0+=tl.where(head==0,dv,0.);a1+=tl.where(head==1,dv,0.);b0+=tl.where(head==0,ds,0.);b1+=tl.where(head==1,ds,0.)
    tl.store(DV+j*4,a0,valid);tl.store(DV+j*4+1,a1,valid);tl.store(DV+j*4+2,b0,valid);tl.store(DV+j*4+3,b1,valid)

class RangePool(torch.autograd.Function):
    @staticmethod
    def forward(ctx,value,ranges,token_queries):
        value=value.contiguous();out=torch.empty(len(ranges),device=value.device);lse=torch.empty_like(out)
        pool_fwd[(len(ranges),)](value,ranges,out,lse,128,enable_fp_fusion=False)
        ctx.save_for_backward(value,ranges,token_queries,out,lse);return out
    @staticmethod
    def backward(ctx,grad):
        value,ranges,tq,out,lse=ctx.saved_tensors;dv=torch.empty_like(value)
        pool_bwd[(triton.cdiv(len(value),128),)](value,ranges,tq,out,lse,grad.contiguous(),dv,len(value),128,enable_fp_fusion=False)
        return dv,None,None

class AdapterReadout(nn.Module):
    def __init__(self,original_heads,residual,width=5120,rank=64):
        super().__init__();self.step=original_heads.step;self.conditional_prefix=original_heads.conditional_prefix;self.rank=rank;self.width=width;self.residual=residual
        self.down=nn.Linear(width,rank,bias=False);self.up=nn.Linear(rank,width,bias=False);nn.init.zeros_(self.up.weight)
        self.query_prefix=nn.Parameter(torch.zeros(width))
        if residual:self.residual_weight=nn.Parameter(torch.zeros(width))
        self.last_r=None
    def token_values(self,bank,index,reference=False):
        prefix_weight=self.residual_weight if self.residual else self.conditional_prefix.weight.flatten()
        weight=torch.stack([self.step.weight.flatten(),prefix_weight,self.query_prefix,self.conditional_prefix.weight.flatten()])
        if reference:
            h=bank[index].float();adapted=h+F.linear(F.gelu(F.linear(h,self.down.weight)),self.up.weight)
            raw=F.linear(h,weight);adapt=F.linear(adapted,weight)
        else:
            projected=FrozenIndexedLinear.apply(bank,index,torch.cat([self.down.weight,weight],0));raw=projected[:,self.rank:];latent=F.gelu(projected[:,:self.rank]);adapt=raw+F.linear(latent,weight@self.up.weight)
        zero=torch.zeros_like(raw[:,0]);values=torch.stack([raw[:,0],adapt[:,1],zero,adapt[:,2]],1)
        base=torch.stack([zero,raw[:,3],zero,zero],1) if self.residual else None
        return values,base
    @staticmethod
    def pool(values,ranges,tq,reference):
        if not reference:return RangePool.apply(values,ranges,tq)
        pooled=[]
        for begin,end,head in ranges.tolist():
            fixed=3*torch.linspace(0,1,end-begin,device=values.device)if head==0 else .003*torch.arange(1-(end-begin),1,device=values.device,dtype=torch.float32)
            score=values[begin:end,2+head]+fixed;pooled.append((score.softmax(0)*values[begin:end,head]).sum())
        return torch.stack(pooled)
    def from_packed(self,x,reference=False):
        bank,index,ranges,tq,order=x;values,base=self.token_values(bank,index,reference);pair=self.pool(values,ranges,tq,reference).reshape(-1,2)[order]
        z=pair[:,0]+self.step.bias;u=pair[:,1]+self.conditional_prefix.bias
        if self.residual:u=u+self.pool(base,ranges,tq,reference).reshape(-1,2)[order,1]
        self.last_r=u.sigmoid().detach()
        return torch.stack([F.logsigmoid(z),F.logsigmoid(-z)+F.logsigmoid(u),F.logsigmoid(-z)+F.logsigmoid(-u)],1)
    def forward_positions(self,x,batch=None):
        ids=list(range(len(x.lookup)))if batch is None else batch.detach().cpu().tolist();return self.from_packed(x.pack(ids))

def optimizer(net):
    if not net.residual:return torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
    regular=[net.down.weight,net.up.weight,net.residual_weight];special={id(p)for p in regular};other=[p for p in net.parameters()if id(p)not in special]
    return torch.optim.Adam([{'params':other,'weight_decay':.0001},{'params':regular,'weight_decay':.001}],lr=.001)
