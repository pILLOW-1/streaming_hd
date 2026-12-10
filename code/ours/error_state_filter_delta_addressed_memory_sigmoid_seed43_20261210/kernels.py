"""One scan per retained trajectory with analytic reverse-mode derivatives."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(Z, K, Off, Gates, Out, Omega, M, N, Extra, D: tl.constexpr, DIAG: tl.constexpr):
    row = tl.program_id(0)
    start, end = tl.load(Off+row), tl.load(Off+row+1)
    j = tl.arange(0,D)
    gamma, lr, le = tl.load(Gates), tl.load(Gates+1), tl.load(Gates+2)
    m = tl.full((D,),0,tl.float32)
    n = tl.full((D,),0,tl.float32)
    p, w = 0., 0.
    for t in range(start,end):
        k = tl.load(K+t*D+j)
        x, z = tl.sum(k*m,0), tl.sum(k*n,0)
        a = tl.minimum(x*x/(tl.sum(m*m,0)+1.e-8),1.)
        b = tl.minimum(z*z/(tl.sum(n*n,0)+1.e-8),1.)
        q = tl.sigmoid(tl.load(Z+t*3)+gamma*a)
        rho = tl.sigmoid(tl.load(Z+t*3+1))*(1.-lr*(1.-a))
        eta = tl.sigmoid(tl.load(Z+t*3+2))*(1.-le*(1.-b))
        keep = 1.-q
        pp = tl.minimum(q+keep*(p*(1.-rho)+w*eta),1.)
        w = keep*(p*rho+w*(1.-eta))
        p = pp
        trans = keep*(rho*x-eta*z)
        m += k*(q*(1.-x)-trans)
        n += k*trans
        tl.store(M+t*D+j,m)
        tl.store(N+t*D+j,n)
        if DIAG:
            tl.store(Extra+2*t,a)
            tl.store(Extra+2*t+1,tl.sigmoid(tl.load(Z+t*3+1)))
        tl.store(Omega+t,w)
        tl.store(Out+4*t,q)
        tl.store(Out+4*t+1,p)
        tl.store(Out+4*t+2,rho)
        tl.store(Out+4*t+3,eta)


@triton.jit
def _backward(Z,K,Off,Gates,Out,Omega,M,N,G,DZ,DK,DG,D:tl.constexpr):
    row = tl.program_id(0)
    start, end = tl.load(Off+row),tl.load(Off+row+1)
    j = tl.arange(0,D)
    gamma, lr, le = tl.load(Gates), tl.load(Gates+1), tl.load(Gates+2)
    dm = tl.full((D,),0,tl.float32)
    dn = tl.full((D,),0,tl.float32)
    dp, dw = 0.,0.
    dgamma, dlr, dle = 0.,0.,0.
    for i in range(end-start):
        t = end-1-i
        m = tl.load(M+(t-1)*D+j,mask=t>start,other=0.)
        n = tl.load(N+(t-1)*D+j,mask=t>start,other=0.)
        p = tl.load(Out+(t-1)*4+1,mask=t>start,other=0.)
        w = tl.load(Omega+t-1,mask=t>start,other=0.)
        q,rho,eta = tl.load(Out+t*4),tl.load(Out+t*4+2),tl.load(Out+t*4+3)
        keep = 1.-q
        dp = tl.where(q+keep*(p*(1.-rho)+w*eta)<=1., dp+tl.load(G+t*4+1),0.)
        k = tl.load(K+t*D+j)
        x,z = tl.sum(k*m,0),tl.sum(k*n,0)
        norm_m,norm_n = tl.sum(m*m,0)+1.e-8,tl.sum(n*n,0)+1.e-8
        raw_a, raw_b = x*x/norm_m, z*z/norm_n
        a,b = tl.minimum(raw_a,1.),tl.minimum(raw_b,1.)
        base_r,base_e = tl.sigmoid(tl.load(Z+3*t+1)),tl.sigmoid(tl.load(Z+3*t+2))
        trans = keep*(rho*x-eta*z)
        gm_key = tl.sum(dm*k,0)
        dt = tl.sum(dn*k,0)-gm_key
        dr = tl.load(G+t*4+2)+keep*(p*(dw-dp)+dt*x)
        de = tl.load(G+t*4+3)+keep*(w*(dp-dw)-dt*z)
        dq_logit = tl.load(G+t*4)*q*(1.-q)
        da = tl.where(raw_a<=1.,dq_logit*gamma+dr*base_r*lr,0.)
        db = tl.where(raw_b<=1.,de*base_e*le,0.)
        dx = -q*gm_key+keep*rho*dt+2.*da*x/norm_m
        dz = -keep*eta*dt+2.*db*z/norm_n
        tl.store(DK+t*D+j,dm*(q*(1.-x)-trans)+dn*trans+dx*m+dz*n)
        dm += dx*k-2.*da*raw_a/norm_m*m
        dn += dz*k-2.*db*raw_b/norm_n*n
        tl.store(DZ+3*t,dq_logit)
        tl.store(DZ+3*t+1,dr*(1.-lr*(1.-a))*base_r*(1.-base_r))
        tl.store(DZ+3*t+2,de*(1.-le*(1.-b))*base_e*(1.-base_e))
        dgamma += dq_logit*a
        dlr += dr*base_r*(a-1.)
        dle += de*base_e*(b-1.)
        new_dp = keep*((1.-rho)*dp+rho*dw)
        dw = keep*(eta*dp+(1.-eta)*dw)
        dp = new_dp
    tl.store(DG+row*3,dgamma)
    tl.store(DG+row*3+1,dlr)
    tl.store(DG+row*3+2,dle)


class DeltaScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, keys, offsets, gates):
        out = logits.new_empty((len(logits),4))
        omega = logits.new_empty(len(logits))
        m,n = torch.empty_like(keys),torch.empty_like(keys)
        _forward[(len(offsets)-1,)](logits,keys,offsets,gates,out,omega,m,n,out,keys.shape[1],False,enable_fp_fusion=False)
        ctx.save_for_backward(logits,keys,offsets,gates,out,omega,m,n)
        return out

    @staticmethod
    def backward(ctx, grad):
        logits,keys,offsets,gates,out,omega,m,n = ctx.saved_tensors
        dz,dk = torch.empty_like(logits),torch.empty_like(keys)
        dg = gates.new_empty((len(offsets)-1,3))
        _backward[(len(offsets)-1,)](logits,keys,offsets,gates,out,omega,m,n,grad.contiguous(),dz,dk,dg,keys.shape[1],enable_fp_fusion=False)
        return dz,dk,None,dg.sum(0)

@torch.no_grad()
def diagnostic_events(logits, keys, offsets, gates):
    out = logits.new_empty((len(logits),4))
    extra = logits.new_empty((len(logits),2))
    omega = logits.new_empty(len(logits))
    m,n = torch.empty_like(keys),torch.empty_like(keys)
    _forward[(len(offsets)-1,)](logits,keys,offsets,gates,out,omega,m,n,extra,keys.shape[1],True,enable_fp_fusion=False)
    return torch.cat((out,extra),dim=1)
