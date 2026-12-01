"""Fused exact exponential weighted sums and coefficient derivatives; frozen tokens."""
import torch
import triton
import triton.language as tl

@triton.jit
def pool_kernel(X,BOUNDS,BS,BP,E,C,DE,DC,D:tl.constexpr,BC:tl.constexpr,BT:tl.constexpr):
    row=tl.program_id(0);col=tl.program_id(1)*BC+tl.arange(0,BC)
    begin=tl.load(BOUNDS+row*3);left=tl.load(BOUNDS+row*3+1);end=tl.load(BOUNDS+row*3+2)
    bs=tl.load(BS);bp=tl.load(BP)
    step_anchor=tl.where(bs>=0,1.,0.)
    prefix_anchor=tl.where(bp>=0,end-1,begin)
    sn=tl.full((BC,),0,tl.float32);pn=tl.full((BC,),0,tl.float32)
    sm=tl.full((BC,),0,tl.float32);pm=tl.full((BC,),0,tl.float32)
    sd=0.;pd=0.;su=0.;pu=0.
    for first in range(begin,end,BT):
        j=first+tl.arange(0,BT);valid=j<end
        u=(j-left).to(tl.float32)/tl.maximum(end-left-1,1)
        v=(j-prefix_anchor).to(tl.float32)
        sw=tl.where(valid&(j>=left),tl.exp(bs*(u-step_anchor)),0.)
        pw=tl.where(valid,tl.exp(bp*v),0.)
        x=tl.load(X+j[:,None]*D+col[None,:],valid[:,None]&(col[None,:]<D),0).to(tl.float32)
        sn+=tl.sum(x*sw[:,None],0);pn+=tl.sum(x*pw[:,None],0)
        sm+=tl.sum(x*(sw*u)[:,None],0);pm+=tl.sum(x*(pw*v)[:,None],0)
        sd+=tl.sum(sw,0);pd+=tl.sum(pw,0);su+=tl.sum(sw*u,0);pu+=tl.sum(pw*v,0)
    e=sn/sd;c=pn/pd
    tl.store(E+row*D+col,e,col<D);tl.store(C+row*D+col,c,col<D)
    tl.store(DE+row*D+col,sm/sd-e*(su/sd),col<D)
    tl.store(DC+row*D+col,pm/pd-c*(pu/pd),col<D)

class ExponentialPools(torch.autograd.Function):
    @staticmethod
    def forward(ctx,tokens,bounds,beta_step,beta_prefix):
        if bounds.shape[1]==2:bounds=torch.cat([torch.zeros_like(bounds[:,:1]),bounds],1)
        assert tokens.is_contiguous()and bounds.is_contiguous()and bounds.shape[1]==3
        shape=(len(bounds),tokens.shape[1]);out=[torch.empty(shape,dtype=torch.float32,device=tokens.device)for _ in range(4)]
        pool_kernel[(len(bounds),triton.cdiv(shape[1],64))](tokens,bounds,beta_step,beta_prefix,*out,shape[1],64,32,num_warps=4,enable_fp_fusion=False)
        ctx.save_for_backward(out[2],out[3]);return out[0],out[1]
    @staticmethod
    def backward(ctx,ge,gc):
        de,dc=ctx.saved_tensors
        return None,None,(ge*de).sum(),(gc*dc).sum()

def gate():
    import json,copy
    torch.manual_seed(42);worst_pool=0.;worst_grad=0.
    for width in [8,5120]:
      for n in [31,421]:
       tokens=torch.randn(n,width,device='cuda').bfloat16()
       bounds=torch.tensor([[0,0,1],[0,2,9],[0,12,19],[10,24,n]],device='cuda')
       for bs,bp in [(3.,.003),(-2.,-.017),(0.,0.),(4.2,.11)]:
        a=torch.tensor(bs,device='cuda',requires_grad=True);b=torch.tensor(bp,device='cuda',requires_grad=True)
        e,c=ExponentialPools.apply(tokens,bounds,a,b);es=[];cs=[]
        for begin,left,end in bounds.tolist():
            raw=tokens.float();bag=raw[left:end];u=torch.linspace(0,1,len(bag),device='cuda')
            es.append(((a*u).softmax(0)[:,None]*bag).sum(0))
            v=torch.arange(end-begin,device='cuda',dtype=torch.float32)
            cs.append(((b*v).softmax(0)[:,None]*raw[begin:end]).sum(0))
        er,cr=torch.stack(es),torch.stack(cs)
        worst_pool=max(worst_pool,float((e-er).abs().max().detach()),float((c-cr).abs().max().detach()))
        assert torch.allclose(e,er,atol=3e-6,rtol=3e-5),(width,n,bs,bp,'step')
        assert torch.allclose(c,cr,atol=3e-6,rtol=3e-5),(width,n,bs,bp,'prefix')
        ge=torch.randn_like(e);gc=torch.randn_like(c)
        x=torch.autograd.grad((e*ge).sum()+(c*gc).sum(),(a,b))
        y=torch.autograd.grad((er*ge).sum()+(cr*gc).sum(),(a,b))
        for v,w in zip(x,y):
            worst_grad=max(worst_grad,float((v-w).abs().detach()))
            assert torch.allclose(v,w,atol=.01,rtol=5e-4),(width,n,bs,bp,v,w)
    return dict(status='PASS',max_pool_abs_error=worst_pool,max_scalar_gradient_abs_error=worst_grad,algebraically_identical=True,FP32_reduction_order_changes=True,negative_zero_positive_coefficients=True)

if __name__=='__main__':
    import json
    print(json.dumps(gate()))
