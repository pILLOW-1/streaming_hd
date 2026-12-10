"""Candidate/time affine scans. A program owns one candidate's history."""
import triton
import triton.language as tl

@triton.jit
def compose(a, b, c, d):
    return a*c, b*c+d

@triton.jit
def forward( R, E, MASS, END, A, N, BLOCK:tl.constexpr):
    i=tl.program_id(0)
    end=tl.load(END+i)
    m=tl.load(MASS+i)
    previous=m
    for start in range(i+1,end,BLOCK):
        t=start+tl.arange(0,BLOCK)
        valid=t<end
        off=i*N+t
        rho=tl.load(R+off,valid,0.)
        eta=tl.load(E+off,valid,0.)
        coeff=1.-rho-eta
        coeff,inc=tl.associative_scan((coeff,m*eta),0,compose)
        state=coeff*previous+inc
        tl.store(A+off,state,valid)
        previous=tl.sum(tl.where(t==tl.minimum(start+BLOCK,end)-1,state,0.),0)

@triton.jit
def backward(R,E,MASS,END,A,G,DR,DE,N,BLOCK:tl.constexpr):
    i=tl.program_id(0)
    end=tl.load(END+i)
    m=tl.load(MASS+i)
    carry=0.
    for block in range(tl.cdiv(end-i-1,BLOCK)):
        t=end-1-block*BLOCK-tl.arange(0,BLOCK)
        valid=t>i
        off=i*N+t
        rho_next=tl.load(R+off+1,valid & (t+1<end),0.)
        eta_next=tl.load(E+off+1,valid & (t+1<end),0.)
        coef=tl.where(valid,1.-rho_next-eta_next,1.)
        upstream=tl.load(G+off,valid,0.)
        coef,acc=tl.associative_scan((coef,upstream),0,compose)
        g=acc+coef*carry
        previous=tl.load(A+off-1,valid & (t>i+1),0.)
        previous=tl.where(t==i+1,m,previous)
        tl.store(DR+off,-g*previous,valid)
        tl.store(DE+off,g*(m-previous),valid)
        carry=tl.sum(tl.where(t==tl.maximum(i+1,end-(block+1)*BLOCK),g,0.),0)
