"""FP32 candidate-conditioned attention over frozen raw tokens; deterministic gradients."""
import math
import torch
import triton
import triton.language as tl

class FrozenIndexedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,bank,index,weight):
        ctx.save_for_backward(bank,index,weight)
        out=torch.empty((len(index),len(weight)),device=bank.device,dtype=torch.float32)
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
def attn_fwd(Q,KV,RANGE,OUT,LSE,R:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);dims=tl.arange(0,R);q=tl.load(Q+i*R+dims)
    begin=tl.load(RANGE+i*2);end=tl.load(RANGE+i*2+1)
    maximum=-float('inf');den=0.;num=0.
    for first in range(begin,end,B):
        j=first+tl.arange(0,B);valid=j<end
        k=tl.load(KV+j[:,None]*(R+1)+dims[None,:],valid[:,None],0)
        v=tl.load(KV+j*(R+1)+R,valid,0)
        score=tl.sum(k*q[None,:],1)*(R**-0.5);score=tl.where(valid,score,-float('inf'))
        new_max=tl.maximum(maximum,tl.max(score,0));scale=tl.exp(maximum-new_max)
        p=tl.exp(score-new_max);num=num*scale+tl.sum(p*v,0);den=den*scale+tl.sum(p,0);maximum=new_max
    tl.store(OUT+i,num/den);tl.store(LSE+i,maximum+tl.log(den))

@triton.jit
def attn_dq(Q,KV,RANGE,OUT,LSE,G,DQ,R:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);dims=tl.arange(0,R);q=tl.load(Q+i*R+dims);a=tl.load(OUT+i);z=tl.load(LSE+i);g=tl.load(G+i)
    begin=tl.load(RANGE+i*2);end=tl.load(RANGE+i*2+1);result=tl.full((R,),0,tl.float32)
    for first in range(begin,end,B):
        j=first+tl.arange(0,B);valid=j<end
        k=tl.load(KV+j[:,None]*(R+1)+dims[None,:],valid[:,None],0);v=tl.load(KV+j*(R+1)+R,valid,0)
        s=tl.sum(k*q[None,:],1)*(R**-0.5);p=tl.where(valid,tl.exp(s-z),0.)
        ds=p*(v-a)*g;result+=tl.sum(k*ds[:,None],0)*(R**-0.5)
    tl.store(DQ+i*R+dims,result)

@triton.jit
def attn_dkv(Q,KV,RANGE,TOKEN_QUERIES,OUT,LSE,G,DKV,R:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0);dims=tl.arange(0,R);k=tl.load(KV+j*(R+1)+dims);v=tl.load(KV+j*(R+1)+R)
    begin=tl.load(TOKEN_QUERIES+j*2);end=tl.load(TOKEN_QUERIES+j*2+1)
    dk=tl.full((R,),0,tl.float32);dv=0.
    for first in range(begin,end,B):
        i=first+tl.arange(0,B);mask=i<end
        qb=tl.load(RANGE+i*2,mask,0);qe=tl.load(RANGE+i*2+1,mask,0);valid=mask&(j>=qb)&(j<qe)
        q=tl.load(Q+i[:,None]*R+dims[None,:],mask[:,None],0)
        a=tl.load(OUT+i,mask,0);z=tl.load(LSE+i,mask,0);g=tl.load(G+i,mask,0)
        s=tl.sum(q*k[None,:],1)*(R**-0.5);p=tl.where(valid,tl.exp(s-z),0.)
        ds=p*(v-a)*g;dk+=tl.sum(q*ds[:,None],0)*(R**-0.5);dv+=tl.sum(p*g,0)
    tl.store(DKV+j*(R+1)+dims,dk);tl.store(DKV+j*(R+1)+R,dv)

class CandidateAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,kv,ranges,token_queries):
        q=q.contiguous();kv=kv.contiguous();r=q.shape[1]
        a=torch.empty(len(q),device=q.device);lse=torch.empty_like(a)
        attn_fwd[(len(q),)](q,kv,ranges,a,lse,r,128,num_warps=4,enable_fp_fusion=False)
        ctx.save_for_backward(q,kv,ranges,token_queries,a,lse);return a
    @staticmethod
    def backward(ctx,g):
        q,kv,ranges,token_queries,a,lse=ctx.saved_tensors;dq=torch.empty_like(q);dkv=torch.empty_like(kv);g=g.contiguous();r=q.shape[1]
        attn_dq[(len(q),)](q,kv,ranges,a,lse,g,dq,r,128,num_warps=4,enable_fp_fusion=False)
        attn_dkv[(len(kv),)](q,kv,ranges,token_queries,a,lse,g,dkv,r,64,num_warps=4,enable_fp_fusion=False)
        return dq,dkv,None,None

def reference(q,kv,ranges):
    r=q.shape[1];outputs=[]
    for row,(begin,end)in zip(q,ranges.tolist()):
        scores=kv[begin:end,:r]@row/math.sqrt(r);outputs.append(scores.softmax(0)@kv[begin:end,r])
    return torch.stack(outputs)
