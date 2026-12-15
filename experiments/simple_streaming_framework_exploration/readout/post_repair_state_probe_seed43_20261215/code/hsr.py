import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/post_repair_state_probe_seed43_20261215')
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
def auc(y,s):return round(float(100*roc_auc_score(y,s)),5)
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
assert layer==CFG[dom]
leaf=ROOT.parent/LC['historical_control']/dom/'CurrentStepFilterWD1e2'/f'layer_{layer:02d}'/'val.npz'
assert m.sha(leaf)==LC['pins'][dom][1]
with np.load(leaf,allow_pickle=False) as f:
    for a,b in [('position_id',va.keys),('y',vy),('c',vc)]:assert np.array_equal(f[a].reshape(-1),np.asarray(b).reshape(-1))
    wd=f['probability'][:,:2].astype(float).sum(1)
assert np.isfinite(X[:1].cpu().numpy()).all() and np.isfinite(wd).all()
# One fixed balanced linear readout per domain, no VAL tuning.
idx=np.where(th & (ty==0))[0]
torch.manual_seed(42)
T=F.normalize(X[idx],dim=1)*32
Y=torch.as_tensor(tc[idx],device=DEV,dtype=torch.float)
net=nn.Linear(T.shape[1],1,device=DEV)
nn.init.zeros_(net.weight);nn.init.zeros_(net.bias)
opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
pw=(1-Y).sum()/Y.sum()
for epoch in range(12):
    for b in torch.randperm(len(Y),device=DEV).split(512):
        loss=F.binary_cross_entropy_with_logits(net(T[b]).flatten(),Y[b],pos_weight=pw)
        opt.zero_grad();loss.backward();opt.step()
with torch.no_grad(): z=net(F.normalize(X[N:],dim=1)*32).flatten().cpu().numpy().astype(float)
assert np.isfinite(z).all()
odds=np.log(wd.clip(1e-6,1-1e-6))-np.log1p(-wd.clip(1e-6,1-1e-6))
scores=np.stack([wd,z,odds+z])
pos=np.arange(len(vc))-np.maximum.accumulate(np.where(vs,np.arange(len(vc)),0))
hist=np.cumsum(vc)-vc
hist-=hist[vs][np.cumsum(vs)-1]
assert np.array_equal(hist>0,vh)
runs=np.r_[True,vc[1:]!=vc[:-1]]|vs
first=np.maximum.accumulate(np.where(runs,np.arange(len(vc)),0))
lag=np.arange(len(vc))-first
risk=vh&(vy==0)
# Stable U controls must have remained U for at least the lower lag + 1 steps since a prior U.
bins=np.floor(np.log2(np.stack([pos+1,step_len[N:],hist+1]))).astype(int)
key=bins[0]*10000+bins[1]*100+bins[2]
def metric(mask):
    y=vc[mask]
    if not (y.any() and (1-y).any()):return None
    return [auc(y,s[mask]) for s in scores]
def matched(mask,k):
    from scipy.stats import rankdata
    ix=np.flatnonzero(mask);ix=ix[np.argsort(k[ix])]
    total=0;win=np.zeros(3);used=0
    for g in np.split(ix,np.where(np.diff(k[ix]))[0]+1):
        v=vc[g].astype(bool);a=int(v.sum());b=len(g)-a
        if not a*b:continue
        total+=a*b;used+=b
        win+=rankdata(scores[:,g],axis=1)[:,v].sum(1)-a*(a+1)/2
    return [used,total,(100*win/total).round(4).tolist() if total else None]
rows={}
for lo,hi in [(0,0),(1,1),(2,2),(3,5),(6,10**8)]:
    r=risk&(vc==0)&(lag>=lo)&(lag<=hi)
    u=risk&(vc==1)&(lag>=lo+1)
    missed=r&(wd[first]>=.5)
    mask=r|u
    if lo==0: assert np.array_equal(mask,vm[0])
    rows[str(lo)]=dict(n=[int(a.sum()) for a in (r,u,missed)],auc=metric(mask),matched=matched(mask,key),
        conditional=matched(mask,10*key+np.minimum(9,(10*wd).astype(int))),
        missed=metric(missed|u),missed_matched=matched(missed|u,key))
log(stage='scored',rows=len(rows))
np.savez_compressed(OD/'val_private.npz',position_id=va.keys,y=vy,c=vc,wd=wd,z=z,starts=vs,length=step_len[N:])
result=dict(domain=dom,layer=int(layer),train_rows=len(idx),val=len(vc),eligible=int(risk.sum()),wd=auc(vc,wd),state=metric(risk),rows=rows,sha=m.sha(OD/'val_private.npz'))
assert sum(x['n'][0] for x in rows.values())==int((risk&(vc==0)).sum())
write(OD/'result.json',result)
log(stage='DONE')
