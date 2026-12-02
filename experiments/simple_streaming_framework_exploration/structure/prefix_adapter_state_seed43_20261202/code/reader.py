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

@triton.jit
def causal_gate(Q,G0,G1,START,LENGTH,OUT,N:tl.constexpr,B:tl.constexpr):
    trajectory=tl.program_id(0)*B+tl.arange(0,B)
    valid=trajectory<N
    start=tl.load(START+trajectory,valid,0);length=tl.load(LENGTH+trajectory,valid,0)
    previous=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t
        tl.store(OUT+i,previous,mask)
        q=tl.load(Q+i,mask,0);g0=tl.load(G0+i,mask,0);g1=tl.load(G1+i,mask,0)
        r=previous*g1+(1-previous)*g0
        previous=q+(1-q)*r

class AdapterReadout(nn.Module):
    def __init__(self,original_heads,residual=False,width=5120,rank=64):
        super().__init__();import copy
        assert not residual
        self.step=original_heads.step;self.conditional_prefix=original_heads.conditional_prefix
        self.continuation=copy.deepcopy(self.conditional_prefix)
        self.rank=rank;self.width=width;self.residual=False
        self.down=nn.Linear(width,rank,bias=False);self.up=nn.Linear(rank,width,bias=False);nn.init.zeros_(self.up.weight)
        self.query_prefix=nn.Parameter(torch.zeros(width));self.last_r=None
    def token_values(self,bank,index,reference=False):
        weight=torch.stack([self.step.weight.flatten(),self.conditional_prefix.weight.flatten(),self.query_prefix,self.continuation.weight.flatten()])
        if reference:
            h=bank[index].float();adapted=h+F.linear(F.gelu(F.linear(h,self.down.weight)),self.up.weight)
            raw=F.linear(h,weight);adapt=F.linear(adapted,weight)
        else:
            projected=FrozenIndexedLinear.apply(bank,index,torch.cat([self.down.weight,weight],0));raw=projected[:,self.rank:]
            adapt=raw+F.linear(F.gelu(projected[:,:self.rank]),weight@self.up.weight)
        zero=torch.zeros_like(raw[:,0]);v0=torch.stack([raw[:,0],adapt[:,1],zero,adapt[:,2]],1);v1=torch.stack([raw[:,0],adapt[:,3],zero,adapt[:,2]],1)
        return v0,v1
    @staticmethod
    def pool(values,ranges,tq,reference):
        if not reference:return RangePool.apply(values,ranges,tq)
        pooled=[]
        for begin,end,head in ranges.tolist():
            fixed=3*torch.linspace(0,1,end-begin,device=values.device)if head==0 else .003*torch.arange(1-(end-begin),1,device=values.device,dtype=torch.float32)
            score=values[begin:end,2+head]+fixed;pooled.append((score.softmax(0)*values[begin:end,head]).sum())
        return torch.stack(pooled)
    def from_packed(self,x,reference=False):
        bank,index,ranges,tq,order,history_ranges,starts,lengths,hpos=x
        v0,v1=self.token_values(bank,index,reference)
        with torch.no_grad():
            h0=self.pool(v0.detach(),history_ranges,tq,reference).reshape(-1,2)
            h1=self.pool(v1.detach(),history_ranges,tq,reference).reshape(-1,2)
            q=(h0[:,0]+self.step.bias).sigmoid();g0=(h0[:,1]+self.conditional_prefix.bias).sigmoid();g1=(h1[:,1]+self.continuation.bias).sigmoid()
            gates=torch.empty_like(q)
            if reference:
                for start,length in zip(starts.tolist(),lengths.tolist()):
                    previous=q.new_zeros(())
                    for i in range(start,start+length):
                        gates[i]=previous;r=previous*g1[i]+(1-previous)*g0[i];previous=q[i]+(1-q[i])*r
            else:causal_gate[(triton.cdiv(len(starts),32),)](q,g0,g1,starts,lengths,gates,len(starts),32,enable_fp_fusion=False)
            gate=gates[hpos];self.last_gate=gate
        pair0=self.pool(v0,ranges,tq,reference).reshape(-1,2)[order]
        pair1=self.pool(v1,ranges,tq,reference).reshape(-1,2)[order]
        z=pair0[:,0]+self.step.bias;l0=pair0[:,1]+self.conditional_prefix.bias;l1=pair1[:,1]+self.continuation.bias
        lr=torch.logaddexp(gate.log()+F.logsigmoid(l1),torch.log1p(-gate)+F.logsigmoid(l0))
        ln=torch.logaddexp(gate.log()+F.logsigmoid(-l1),torch.log1p(-gate)+F.logsigmoid(-l0))
        self.last_r=lr.exp().detach()
        return torch.stack([F.logsigmoid(z),F.logsigmoid(-z)+lr,F.logsigmoid(-z)+ln],1)
    def forward_positions(self,x,batch=None):
        ids=list(range(len(x.lookup)))if batch is None else batch.detach().cpu().tolist();return self.from_packed(x.pack(ids))

def optimizer(net):return torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
