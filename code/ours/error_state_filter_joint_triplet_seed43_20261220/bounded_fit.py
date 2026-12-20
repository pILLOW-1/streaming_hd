"""Bound peak memory on unusually long trajectories. Exact first derivatives."""
import runpy,sys,torch
import pool_v4 as pool
from torch.nn import functional as F
original=pool.direct_loss
limit=1 if sys.argv[1]=='check' else 4000000
def bounded(z,y,c,splits):
    A,B,C=y==1,(y==0)&(c==1),c==0
    s=z[:,0].double()
    sa,sb,sc=s[A],s[B],s[C]
    count=len(sa)*len(sb)*len(sc)
    if count<=limit:return original(z,y,c,splits)
    out=pool.scan(z,splits)
    base=F.binary_cross_entropy(out[:,:2],torch.stack([y,c],1).to(z),reduction='sum')/len(y)
    u=torch.logit(out[:,1].double(),eps=1e-12)
    ua,ub,uc=u[A],u[B],u[C]
    x=(torch.maximum(sc[None,:]-sa[:,None],uc[None,:]-ua[:,None]),sb[None,:]-sa[:,None],uc[None,:]-ub[:,None])
    shared,ab,bc=[t.detach().requires_grad_() for t in x]
    loss=s.new_zeros(())
    size=max(1,limit//(len(sb)*len(sc)))
    for i in range(0,len(sa),size):
        for j in range(0,len(sb),max(1,limit//(size*len(sc)))):
            b=slice(j,j+max(1,limit//(size*len(sc))))
            part=torch.logaddexp(F.softplus(shared[i:i+size])[:,None,:],
                torch.logaddexp(ab[i:i+size,b,None],bc[None,b,:])).sum()/count
            part.backward()
            loss+=part.detach()
    return base+loss+sum(((a-a.detach())*b.grad).sum() for a,b in zip(x,(shared,ab,bc)))
pool.direct_loss=bounded
if sys.argv[1]=='check':
    runpy.run_path('pool_gate.py',run_name='__main__')
else:
    runpy.run_path('cache_fit.py',run_name='__main__')
