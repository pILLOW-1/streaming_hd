import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/science_action_inputs_seed43_20261214')
sys.path.insert(0, str(REMOTE))
os.chdir(REMOTE)
from base import *  # noqa: F401,F403  (np, torch, m, Inputs, ROOT, write, roc_auc_score)
import torch.nn as nn
import torch.nn.functional as F
import source_cache

CODE = Path(__file__).resolve().parent
CFG = json.loads((CODE / 'config.json').read_text())
dom = sys.argv[1]
LC = m.rd(REMOTE / 'config.json')
OD = OUT / dom
OD.mkdir(parents=True, exist_ok=True)
T0 = time.time()
DEV = 'cuda'



def log(**k):
    print(json.dumps(dict(k, t=round(time.time() - T0, 1), dom=dom,
                          gpu=round(torch.cuda.max_memory_allocated() / 2**30, 2))), flush=True)


m.setup()
torch.use_deterministic_algorithms(False)
if dom == 'Science':
    source_cache.ROOT = OUT
    (OUT / 'control').mkdir(parents=True, exist_ok=True)
    source_cache.build(0)
layer = LC['layers'][dom]
inp = Inputs(dom, layer, ['train', 'val'])
tr, va = inp.data['train'], inp.data['val']
assert not set(tr.group) & set(va.group)
log(stage='loaded', layer=layer, tokens=int(inp.bank.shape[0]))

# ---- step table over the token bank (bank order = train records then val records)
bank = inp.bank
N = bank.shape[0]
step_start, step_len, part_steps = [], [], {}
pos = 0
for part in ('train', 'val'):
    first = len(step_start)
    for arr, sizes in inp.rows[part]:
        sizes = [int(s) for s in sizes]
        assert len(arr) == sum(sizes) and min(sizes) >= 1
        for s in sizes:
            step_start.append(pos); step_len.append(s); pos += s
    part_steps[part] = (first, len(step_start))
    assert part_steps[part][1] - first == len(inp.data[part].y)
assert pos == N
step_start = np.asarray(step_start, np.int64); step_len = np.asarray(step_len, np.int64)
S = len(step_start)

# ---- Exponential pooling of each step at full width
def to_float(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).to(DEV).view(torch.bfloat16).float()

# WD probabilities: fixed predictions only. No TEST.
leaf=ROOT.parent/LC['historical_control']/dom/'CurrentStepFilterWD1e2'/f'layer_{layer:02d}'
assert m.sha(leaf/'val.npz')==LC['pins'][dom][1]
with np.load(leaf/'val.npz',allow_pickle=False) as z:
    assert np.array_equal(z['position_id'],va.keys) and np.array_equal(z['y'],va.y) and np.array_equal(z['c'],va.c)
    q=z['probability'][:,0].astype(float)
    p=q+z['probability'][:,1]
    rho=z['rho'].astype(float)
def meta(d):
    y,c=np.asarray(d.y,int),np.asarray(d.c,int)
    starts=np.zeros(len(c),bool)
    offset=0
    for rec in d.records:
        ids=rec['retained_original_step_ids']
        assert len(ids)>0 and list(ids)==sorted(set(ids))
        starts[offset]=True;offset+=len(ids)
    assert offset==len(c) and (y<=c).all()
    prev=np.roll(c,1);prev[starts]=0
    h=np.zeros(len(c),bool)
    for i in range(1,len(h)):
        h[i]=not starts[i] and (h[i-1] or prev[i])
    return starts,y,c,h,[(prev==1)&(y==0),(prev==0)&h&(y==0)]
ts,ty,tc,th,tm=meta(tr)
vs,vy,vc,vh,vm=meta(va)
# Recover original transition when possible. First zero-mass rows have no effect.
eta=np.zeros(len(q));missing=0;P=W=err=0.
for i in range(len(q)):
    if vs[i]:P=W=0.
    coeff=(1-q[i])*W
    if coeff>1e-9:
        eta[i]=np.clip((p[i]-q[i]-(1-q[i])*P*(1-rho[i]))/coeff,0,1)
    else:missing+=int(not vs[i])
    P,W=q[i]+(1-q[i])*(P*(1-rho[i])+W*eta[i]),(1-q[i])*(P*rho[i]+W*(1-eta[i]))
    err=max(err,abs(P-p[i]))
assert err<3e-6
def auc(y,s):return round(float(100*roc_auc_score(y,s)),5)
def metrics(a,b):
    P=W=0.;pred=[]
    for i in range(len(q)):
        if vs[i]:P=W=0.
        P,W=q[i]+(1-q[i])*(P*(1-a[i])+W*b[i]),(1-q[i])*(P*a[i]+W*(1-b[i]))
        pred.append(P)
    pred=np.array(pred)
    assert (pred>=q-1e-7).all() and max(pred)<1+1e-6
    pre=(vc==1)|~vh;post=(vc==1)|vh
    return dict(overall=auc(vc,pred),pre=auc(vc[pre],pred[pre]),post=auc(vc[post],pred[post]),repair=auc(1-vc[vm[0]],a[vm[0]]),reentry=auc(vc[vm[1]],b[vm[1]]))
results={'WD':metrics(rho,eta)}
assert abs(results['WD']['overall']-auc(vc,p))<.001
log(stage='base',**results['WD'])
# Exponential pool; contiguous retained original token bank
X=torch.empty((S,5120),device=DEV)
i=0
while i<S:
    j=i+1
    while j<S and step_start[j]+step_len[j]-step_start[i]<=16384:j+=1
    x=to_float(bank[int(step_start[i]):int(step_start[j-1]+step_len[j-1])])
    lens=torch.as_tensor(step_len[i:j],device=DEV)
    seg=torch.repeat_interleave(torch.arange(j-i,device=DEV),lens)
    local=torch.arange(len(x),device=DEV)-(lens.cumsum(0)-lens)[seg]
    w=(3*local/(lens[seg]-1).clamp_min(1)).exp()
    w/=torch.segment_reduce(w,'sum',lengths=lens)[seg]
    X[i:j]=torch.segment_reduce(x*w[:,None],'sum',lengths=lens)
    i=j
N=len(tc)
assert S==N+len(vc)
from state_model import _NativeFilter,torch_filter
assert dom=='Science' and layer==47
def forward(z,Q,lens):
    keep,r,u=z.double().unbind(1)
    return _NativeFilter.apply(torch.stack((torch.logit(Q.detach()),r-torch.logaddexp(keep,u),u-torch.logaddexp(keep,r)),1),lens)
zz=torch.randn(8,3,dtype=torch.double,requires_grad=True)
qq=torch.rand(8,dtype=torch.double)
test=forward(zz,qq,[3,5])
ref=torch_filter(torch.logit(torch.cat([qq[:,None],zz.softmax(1)[:,1:]],1)),[3,5])
assert torch.allclose(test,ref) and torch.allclose(torch.autograd.grad(test[:,1].sum(),zz)[0],torch.autograd.grad(ref[:,1].sum(),zz)[0])
qfile=ROOT.parent/LC['previous']/dom/'q_train.npz'
with np.load(qfile,allow_pickle=False) as f:
    assert np.array_equal(tr.keys,f['position_id']) and f['q'].shape==(N,)
    Q=torch.tensor(f['q'],device=DEV,dtype=torch.double)
assert torch.isfinite(Q).all() and Q.min()>=0 and Q.max()<=1
Y=torch.tensor(ty,device=DEV);C=torch.tensor(tc,device=DEV)
ends=np.r_[np.flatnonzero(ts),N];lens=np.diff(np.r_[np.flatnonzero(vs),len(vc)]).tolist()
assert len(ends)==len(tr.records)+1
vq=torch.tensor(q,device=DEV)
results['slow05']=metrics(.05*rho,.05*eta)
import triton
import triton.language as tl

@triton.jit
def memory_kernel(Xp,Qp,Wp,Bp,Bounds,Mem,Z,G,DZ,D:tl.constexpr,B:tl.constexpr,BACK:tl.constexpr):
    row=tl.program_id(0)
    lo=tl.load(Bounds+row)
    hi=tl.load(Bounds+row+1)
    j=tl.arange(0,B)
    mask=j<D
    m0=tl.full((B,),0.,tl.float32)
    for ii in range(lo,hi):
        i=hi-1-(ii-lo) if BACK else ii
        x=tl.load(Xp+i*D+j,mask,0.)
        if BACK:
            m1=tl.load(Mem+i*D+j,mask,0.)
            a=tl.load(Z+i*3)
            b=tl.load(Z+i*3+1)
            c=tl.load(Z+i*3+2)
        else:
            m1=m0
            tl.store(Mem+i*D+j,m1,mask)
            a=tl.sum(x*tl.load(Wp+j,mask,0.)+(x-m1)*tl.load(Wp+D+j,mask,0.)+x*m1*tl.load(Wp+2*D+j,mask,0.),0)+tl.load(Bp)
            b=tl.sum(x*tl.load(Wp+3*D+j,mask,0.)+(x-m1)*tl.load(Wp+4*D+j,mask,0.)+x*m1*tl.load(Wp+5*D+j,mask,0.),0)+tl.load(Bp+1)
            c=tl.sum(x*tl.load(Wp+6*D+j,mask,0.)+(x-m1)*tl.load(Wp+7*D+j,mask,0.)+x*m1*tl.load(Wp+8*D+j,mask,0.),0)+tl.load(Bp+2)
            tl.store(Z+i*3,a)
            tl.store(Z+i*3+1,b)
            tl.store(Z+i*3+2,c)
        h=tl.maximum(a,tl.maximum(b,c))
        u=tl.exp(a-h)
        v=tl.exp(b-h)
        w=tl.exp(c-h)
        s=1./(u+v+w)
        retain=(1.-tl.load(Qp+i))*u*s
        if BACK:
            t=retain*tl.sum(m0*(m1-x),0)
            da=tl.load(G+3*i)+t*(1.-u*s)
            db=tl.load(G+3*i+1)-t*v*s
            dc=tl.load(G+3*i+2)-t*w*s
            tl.store(DZ+3*i,da)
            tl.store(DZ+3*i+1,db)
            tl.store(DZ+3*i+2,dc)
            m0=retain*m0+da*(x*tl.load(Wp+2*D+j,mask,0.)-tl.load(Wp+D+j,mask,0.))+db*(x*tl.load(Wp+5*D+j,mask,0.)-tl.load(Wp+4*D+j,mask,0.))+dc*(x*tl.load(Wp+8*D+j,mask,0.)-tl.load(Wp+7*D+j,mask,0.))
        else:
            m0=retain*m1+(1.-retain)*x

class Memory(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,qs,w,b,lens):
        ends=torch.as_tensor(np.r_[0,np.cumsum(lens)],device=DEV,dtype=torch.int32)
        x=x.contiguous();qs=qs.float().contiguous()
        mem=torch.empty_like(x);z=x.new_empty((len(x),3))
        memory_kernel[(len(lens),)](x,qs,w,b,ends,mem,z,z,z,5120,8192,False,num_warps=16)
        ctx.save_for_backward(x,qs,w,b,ends,mem,z)
        return z
    @staticmethod
    def backward(ctx,g):
        x,qs,w,b,ends,mem,z=ctx.saved_tensors
        dz=torch.empty_like(z)
        memory_kernel[(len(ends)-1,)](x,qs,w,b,ends,mem,z,g.contiguous(),dz,5120,8192,True,num_warps=16)
        return None,None,dz.T@torch.cat([x,x-mem,x*mem],1),dz.sum(0),None

def check():
    torch.manual_seed(42)
    net=nn.Linear(15360,3).cuda()
    x=torch.randn(11,5120,device=DEV)
    qb=torch.rand(11,device=DEV);g=torch.randn(11,3,device=DEV)
    ref=[]
    for i in range(11):
        if i in (0,4):mem=torch.zeros_like(x[i])
        z=net(torch.cat([x[i],x[i]-mem,x[i]*mem]))
        ref.append(z);r=(1-qb[i])*z.softmax(0)[0]
        mem=r*mem+(1-r)*x[i]
    fast=Memory.apply(x,qb,net.weight,net.bias,[4,7])
    def grad(a):return torch.autograd.grad((a*g).sum(),list(net.parameters()))
    ref=torch.stack(ref)
    errs=[float((a-b).abs().max()) for a,b in zip([fast,*grad(fast)],[ref,*grad(ref)])]
    log(stage='memory_check',errors=errs)
    assert max(errs)<.001
    return errs

def static_input(arm):
    out=[]
    for a,b in zip(np.r_[np.flatnonzero(ts),N+np.flatnonzero(vs)],np.r_[np.flatnonzero(ts)[1:],N+np.flatnonzero(vs),S]):
        x=X[a:b]
        if arm=='E1':v=x[:-1]
        else:
            u=Q[a:b] if a<N else vq[a-N:b-N]
            if arm=='E2':u=torch.ones_like(u)
            v=((x[:-1]*u[:-1,None]).cumsum(0)/(u[:-1,None].cumsum(0)+1e-8)).float()
        out.append(torch.cat([torch.zeros_like(x[:1]),v]))
    return torch.cat(out)
def logits(net,arm,ix,qs,ls):
    x=X[ix]
    if arm=='E4':return Memory.apply(x,qs,net.weight,net.bias,ls)
    v=memory[ix]
    if arm=='E1':return net(torch.cat([v,x],1))
    if arm=='E2':return net(torch.cat([x,x-v],1))
    return net(torch.cat([x,x-v,x*v],1))

best={};errs=[]
for arm in ['E1','E2','E3','E4']:
    log(stage=arm)
    if arm=='E4':errs=check()
    memory=None if arm=='E4' else static_input(arm)
    weight=0.
    torch.manual_seed(42)
    net=nn.Linear(10240 if arm in ('E1','E2') else 15360,3).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(42)
    rank=None;dst=OD/arm;dst.mkdir(exist_ok=True)
    for epoch in range(1,101):
        order=rng.permutation(len(tr.records)).tolist()
        for ids,pos in batches(tr.records,order):
            idx=torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids]),device=DEV)
            ls=[int(ends[i+1]-ends[i]) for i in ids]
            z=logits(net,arm,idx,Q[idx],ls)
            out=forward(z,Q[idx],ls)
            loss=marginal_bce(out[:,:2],Y[idx],C[idx])
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            data=forward(logits(net,arm,slice(N,None),vq,lens),vq,lens).cpu().numpy()
            assert np.allclose(data[:,0],q) and np.max(data[:,2:].sum(1))<=1+1e-9
            arr=probability_array(data[:,:2])
            val=m.a2.val_stats(va,arr);key=m.a2.rank(val)
            if rank is None or key>rank:
                rank=key;pick=epoch
                m.atomic_torch(dst/'best.pt',net.state_dict())
                snap(dst/'val.npz',probability=arr,position_id=va.keys,y=vy,c=vc,events=data[:,2:])
        m.atomic_torch(dst/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,pick=pick,rank=rank,rng=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        log(stage=arm,epoch=epoch,pick=pick)
        if epoch-pick>=10:break
    with np.load(dst/'val.npz',allow_pickle=False) as f:
        assert np.array_equal(f['position_id'],va.keys) and np.array_equal(f['y'],vy) and np.array_equal(f['c'],vc)
        assert np.allclose(f['probability'][:,0],q)
        a,b=f['events'].T
        results[arm]=metrics(a,b)
        pred=f['probability'][:,:2].sum(1)
        assert abs(results[arm]['overall']-auc(vc,pred))<.0001
        neg=np.sort(pred[vc==0]);pos=pred[vc==1]
        assert abs(50*(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/len(neg)-results[arm]['overall'])<.0001
        last=np.roll(pred,1);flip=(last>=.5)!=(pred>=.5)
        change=vc!=np.roll(vc,1);eligible=vm[0]|vm[1]
        best[arm]=dict(epoch=pick,trained=epoch,sha=m.sha(dst/'val.npz'),stable_flips=int((eligible&~change&flip).sum()),hits=int((eligible&change&flip&((pred>=.5)==vc)).sum()))
    write(OD/'partial.json',dict(results=results,best=best))
write(OD/'result.json',dict(domain=dom,layer=int(layer),val=len(vc),events=[int(r.sum()) for r in vm],step=auc(vy,q),err=float(err),missing=missing,results=results,best=best,q_train_sha=m.sha(qfile),errors=errs))
log(stage='DONE')
