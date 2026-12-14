import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/correction_boundary_readout_seed43_20261214')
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
layer = LC['candidates'][dom][0]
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

# Construct adjacent retained pairs. Labels only specify rows, targets and evaluation strata.
def rows(part):
    d=inp.data[part]
    y,c=np.asarray(d.y,int),np.asarray(d.c,int)
    out=[];off=0
    for t,rec in enumerate(d.records):
        ids=rec['retained_original_step_ids']
        assert list(ids)==sorted(set(ids))
        age=0
        for j in range(len(ids)):
            i=off+j
            if age and not y[i]:
                out.append((part_steps[part][0]+i,1-c[i],t,age,j))
            age=age+1 if c[i] else 0
        off+=len(ids)
    assert off==len(y)
    return np.array(out).T
trr,var=rows('train'),rows('val')
nt=len(trr[0]); idx=np.r_[trr[0],var[0]]
Y=torch.tensor(trr[1],device=DEV,dtype=torch.float64);Y-=Y.mean()
yv=var[1]
def strata(groups):
    from sklearn.metrics import roc_auc_score
    tot=wt=0
    for g in np.unique(groups):
        ii=groups==g
        v=yv[ii]; n=int(v.sum())*(len(v)-int(v.sum()))
        if n:tot+=n*roc_auc_score(v,score[ii]);wt+=n
    return round(100*tot/wt,4) if wt else None
def pool(ind,mode,K):
    out=[]
    for block in np.array_split(ind, max(1,len(ind)//512+1)):
        L=step_len[block].copy(); start=step_start[block].copy()
        if mode=='tail':start+=np.maximum(0,L-K)
        if mode!='exp':L=np.minimum(L,K)
        offsets=np.arange(L.sum())-np.repeat(L.cumsum()-L,L)
        ids=np.repeat(start,L)+offsets
        x=to_float(bank[ids])
        if mode=='exp':
            w=np.exp(3*offsets/np.maximum(1,np.repeat(L-1,L)))
            x*=torch.tensor(w/np.repeat(np.add.reduceat(w,L.cumsum()-L),L),device=DEV,dtype=x.dtype)[:,None]
        out.append(torch.segment_reduce(x,'sum' if mode=='exp' else 'mean', lengths=torch.tensor(L,device=DEV)))
    return torch.cat(out)
results={}
def fit(name,X,matched=True):
    global score
    X=X.double(); X-=X[:nt].mean(0)
    A=X[:nt]
    target=Y.clone()
    if matched:
        # Remove TRAIN stratum means on both sides. No VAL age required to score.
        for age in np.unique(trr[3]):
            ids=torch.as_tensor(np.flatnonzero(trr[3]==age),device=DEV)
            avg=A[ids].mean(0)
            for block in ids.split(1024): A[block]-=avg
            target[ids]-=target[ids].mean()
    G=A.T@A
    G.diagonal().add_(G.diagonal().mean().item()*CFG['ridge'])
    w=torch.linalg.solve(G,A.T@target)
    score=(X[nt:]@w).cpu().numpy()
    assert np.isfinite(score).all()
    age=var[3]; length=step_len[var[0]]
    group=(age*1000+np.floor(np.log2(var[4])).astype(int))*1000+np.floor(np.log2(length)).astype(int)
    results[name]=dict(auc=round(100*roc_auc_score(yv,score),4),within=strata(var[2]),age=strata(age),matched=strata(group))
    log(arm=name,**results[name])
    write(OD/'partial.json',results)
log(stage='pairs',nt=nt,nv=len(yv))

# Reinstatement: does the current opening return to the context before the preceding step?
K=CFG['window']
prior=np.r_[trr[4],var[4]]
before=pool(idx-np.minimum(2,prior),'tail',K)
last=pool(idx-1,'tail',K)
start=pool(idx,'head',K)
results=json.loads((OD/'partial.json').read_text())
assert len(results)==5
# Channelwise agreement between the new displacement and the reverse previous displacement.
def unit(x):
    return F.normalize(x,dim=1)
a=unit(start-last)
b=unit(before-last)
ret=a*b
del a,b,before; torch.cuda.empty_cache()
def scale(x):
    return x/x[:nt].std(0).square().mean().sqrt().clamp_min(1e-10)
joint=torch.cat([scale(start-last),scale(ret)],1)
del ret,start,last; torch.cuda.empty_cache()
fit('return_joint',joint)
write(OD/'result.json',dict(domain=dom,layer=int(layer),train=nt,val=len(yv),positive=int(yv.sum()),results=results))
log(stage='DONE')

