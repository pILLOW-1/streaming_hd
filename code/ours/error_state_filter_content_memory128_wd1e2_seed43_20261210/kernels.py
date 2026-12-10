"""Parallel trajectories, sequential causal steps, analytic reverse-mode transport."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(Z, V, Off, Out, MassR, U, R, D: tl.constexpr):
    row = tl.program_id(0)
    start, end = tl.load(Off+row), tl.load(Off+row+1)
    k = tl.arange(0, D)
    u = tl.full((D,), 0, tl.float32)
    r = tl.full((D,), 0, tl.float32)
    p = 0.
    omega = 0.
    for t in range(start, end):
        v = tl.load(V+t*D+k)
        q = tl.sigmoid(tl.load(Z+3*t))
        rho = tl.sigmoid(tl.load(Z+3*t+1) + tl.sum(tl.where(k<D//2, v*u, 0.),0))
        eta = tl.sigmoid(tl.load(Z+3*t+2) + tl.sum(tl.where(k>=D//2, v*r, 0.),0))
        a = (1.-q)*p*(1.-rho)
        b = (1.-q)*omega*eta
        c = (1.-q)*p*rho
        d = (1.-q)*omega*(1.-eta)
        p = q+a+b
        omega = c+d
        new_u = (q*v+a*u+b*r)/tl.where(p>0.,p,1.)
        r = (c*u+d*r)/tl.where(omega>0.,omega,1.)
        u = new_u
        tl.store(U+t*D+k,u)
        tl.store(R+t*D+k,r)
        tl.store(Out+4*t,q)
        tl.store(Out+4*t+1,p)
        tl.store(Out+4*t+2,rho)
        tl.store(Out+4*t+3,eta)
        tl.store(MassR+t,omega)


@triton.jit
def _backward(V, Off, Out, MassR, U, R, Grad, DZ, DV, D: tl.constexpr):
    row = tl.program_id(0)
    start, end = tl.load(Off+row), tl.load(Off+row+1)
    k = tl.arange(0,D)
    gu = tl.full((D,),0,tl.float32)
    gr = tl.full((D,),0,tl.float32)
    gp = 0.
    gw = 0.
    for i in range(end-start):
        t = end-1-i
        q, p = tl.load(Out+4*t),tl.load(Out+4*t+1)
        rho, eta = tl.load(Out+4*t+2),tl.load(Out+4*t+3)
        omega = tl.load(MassR+t)
        pp = tl.load(Out+4*(t-1)+1,mask=t>start,other=0.)
        pw = tl.load(MassR+t-1,mask=t>start,other=0.)
        up = tl.load(U+(t-1)*D+k,mask=t>start,other=0.)
        rp = tl.load(R+(t-1)*D+k,mask=t>start,other=0.)
        un, rn = tl.load(U+t*D+k),tl.load(R+t*D+k)
        v = tl.load(V+t*D+k)
        du = gu/tl.where(p>0.,p,1.)
        dr = gr/tl.where(omega>0.,omega,1.)
        gp += tl.load(Grad+4*t+1)
        ga = gp + tl.sum(du*(up-un),0)
        gb = gp + tl.sum(du*(rp-un),0)
        gc = gw + tl.sum(dr*(up-rn),0)
        gd = gw + tl.sum(dr*(rp-rn),0)
        ar = (tl.load(Grad+4*t+2)+(1.-q)*pp*(gc-ga))*rho*(1.-rho)
        ae = (tl.load(Grad+4*t+3)+(1.-q)*pw*(gb-gd))*eta*(1.-eta)
        tl.store(DZ+3*t,tl.load(Grad+4*t)*q*(1.-q))
        tl.store(DZ+3*t+1,ar)
        tl.store(DZ+3*t+2,ae)
        tl.store(DV+t*D+k,q*du + tl.where(k<D//2,ar*up,ae*rp))
        gu = (1.-q)*pp*((1.-rho)*du+rho*dr)+tl.where(k<D//2,ar*v,0.)
        gr = (1.-q)*pw*(eta*du+(1.-eta)*dr)+tl.where(k>=D//2,ae*v,0.)
        gp = (1.-q)*((1.-rho)*ga+rho*gc)
        gw = (1.-q)*(eta*gb+(1.-eta)*gd)


class MemoryScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,v,offsets):
        out=z.new_empty((len(z),4))
        omega=z.new_empty(len(z))
        u,r=torch.empty_like(v),torch.empty_like(v)
        _forward[(len(offsets)-1,)](z,v,offsets,out,omega,u,r,v.shape[1],enable_fp_fusion=False)
        ctx.save_for_backward(v,offsets,out,omega,u,r)
        return out

    @staticmethod
    def backward(ctx,upstream):
        v,offsets,out,omega,u,r=ctx.saved_tensors
        dz,dv=v.new_empty((len(v),3)),torch.empty_like(v)
        _backward[(len(offsets)-1,)](v,offsets,out,omega,u,r,upstream.contiguous(),dz,dv,v.shape[1],enable_fp_fusion=False)
        return dz,dv,None
