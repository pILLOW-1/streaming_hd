import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/signed_pair_event_filter_seed43_20261214')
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

# ---- PCA on TRAIN tokens, project all tokens, exp-pool each step at full width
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
torch.manual_seed(42)
X-=X[:N].mean(0)
sample=X[:N][torch.randperm(N,device=DEV)[:30000]]
_,_,V=torch.pca_lowrank(sample,q=48,center=False,niter=4)
Z=F.normalize(X@V[:,:32],dim=1)
del X,sample
prev=Z.roll(1,0);reset=torch.as_tensor(np.r_[ts,vs],device=DEV)
prev[reset]=Z[reset]
u,v=torch.triu_indices(32,32,1,device=DEV)
def feature(x,y):
    return torch.cat([x[i:i+4096][:,u]*y[i:i+4096][:,v]-y[i:i+4096][:,u]*x[i:i+4096][:,v] for i in range(0,len(x),4096)])
B=feature(prev,Z)
assert torch.allclose(B[:128],-feature(Z[:128],prev[:128])) and B[reset].abs().max()==0
def fit(A):
    # Estimate signed evidence rather than a new intercept. Equal-class logistic risk.
    scores=[]
    for mask,target in zip(tm,[1-tc,tc]):
        x=A[:N][torch.as_tensor(mask,device=DEV)].double()
        y=torch.as_tensor(target[mask],device=DEV,dtype=torch.double)
        norm=x.square().sum(1).mean().sqrt().clamp_min(1e-9)
        x=x/norm
        wt=.5*(y/y.sum()+(1-y)/(1-y).sum())
        w=torch.zeros(x.shape[1],device=DEV,dtype=torch.double)
        reg=CFG['penalty']
        for _ in range(8):
            pred=(x@w).sigmoid()
            G=x.T@((wt*pred*(1-pred))[:,None]*x)
            G.diagonal().add_(reg)
            w-=torch.linalg.solve(G,x.T@(wt*(pred-y))+reg*w)
        scores.append((A[N:].double()@w/norm).cpu().numpy())
    return scores
def shift(x,s):
    return x/(x+(1-x)*np.exp(-np.clip(s,-8,8)))
diag={}
for name,Xi in [('difference',Z-prev),('signed',B)]:
    a,b=fit(Xi)
    diag[name]=dict(repair=auc(1-vc[vm[0]],a[vm[0]]),reentry=auc(vc[vm[1]],b[vm[1]]))
    results[name]=metrics(shift(rho,a),shift(eta,b))
    if name=='signed':
        results['reverse']=metrics(shift(rho,-a),shift(eta,-b))
        results['repair_only']=metrics(shift(rho,a),eta)
    log(stage=name,**results[name])
write(OD/'result.json',dict(domain=dom,layer=int(layer),val=len(vc),events=[int(r.sum()) for r in vm],step=auc(vy,q),err=float(err),missing=missing,results=results,evidence=diag))
log(stage='DONE')

