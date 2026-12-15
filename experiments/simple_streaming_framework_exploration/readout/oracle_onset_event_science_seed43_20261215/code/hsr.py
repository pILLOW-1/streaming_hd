import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/oracle_onset_event_science_seed43_20261215')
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
from state_model import _NativeFilter,torch_filter
assert dom=='Science' and layer==47
Y=torch.tensor(ty,device=DEV);C=torch.tensor(tc,device=DEV)
ends=np.r_[np.flatnonzero(ts),N];lens=np.diff(np.r_[np.flatnonzero(vs),len(vc)]).tolist()
assert len(ends)==len(tr.records)+1
assert not any((vm[0]|vm[1]) & vs)
risk=torch.tensor(np.stack(tm,1),device=DEV)
label=torch.stack([1-C,C],1).float()
def stats(y,c,masks,rates):
    return [auc(1-c[masks[0]],rates[masks[0],0]),auc(c[masks[1]],rates[masks[1],1])]
def history(st,c,masks):
    onset=np.full(len(c),-1,dtype=np.int64)
    last=-1;prev=0
    for i in range(len(c)):
        if st[i]:last=-1;prev=0
        onset[i]=last
        if c[i]!=prev:last=i
        prev=c[i]
    ix=np.flatnonzero(masks[0]|masks[1])
    assert np.all(onset[ix]>=np.maximum.accumulate(np.where(st,np.arange(len(c)),0))[ix])
    assert np.all(onset[ix]<ix) and np.all(c[onset[ix]]==c[ix-1])
    change=(c!=np.where(st,0,np.roll(c,1)))
    ref=np.maximum.accumulate(np.where(change,np.arange(len(c)),-1))
    assert np.array_equal(ref[ix-1],onset[ix])
    return onset
a=history(ts,tc,tm);v=history(vs,vc,vm)
ages=np.arange(len(vc))-v
idx=np.r_[a,np.where(v<0,-1,v+N)]
on=X[torch.tensor(idx.clip(min=0),device=DEV)]
on[torch.tensor(idx<0,device=DEV)]=0
age=torch.tensor(np.where(idx<0,0,np.arange(S)-idx),device=DEV,dtype=torch.float32).log1p()[:,None]
def rankcheck(y,s):
    pos=s[y==1];neg=np.sort(s[y==0])
    return 50*(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/len(neg)
def check(rates):
    assert rates.shape==(len(vc),2) and np.isfinite(rates).all()
    aucs=stats(vy,vc,vm,rates);matched=[];pairs=[]
    for j,mask in enumerate(vm):
        tags=(vc if j else 1-vc)[mask];score=rates[mask,j]
        assert abs(rankcheck(tags,score)-aucs[j])<.0001
        z=ages[mask];value=count=0
        for level in np.unique(z):
            sub=z==level;y=tags[sub]
            n=int(y.sum()*(len(y)-y.sum()))
            if n:
                count+=n;value+=n*rankcheck(y,score[sub])
        matched.append(round(value/count,5));pairs.append(count)
    return dict(val=aucs,age_matched=matched,pairs=pairs)
def load(path):
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f['position_id'],va.keys) and np.array_equal(f['y'],vy) and np.array_equal(f['c'],vc)
        return check(f['events'])
prior=OUT.parent/CFG['prior']/dom/'E0/val.npz'
assert m.sha(prior)==CFG['pin']
results={'E0':load(prior)}
assert results['E0']['val']==[CFG['E0']['repair'],CFG['E0']['reentry']]
results['E0'].update(train=CFG['E0']['train'],sha=CFG['pin'],epoch=8)
cos=F.cosine_similarity(X[N:],on[N:]).cpu().numpy()
controls={'negative_age':check(np.stack([-ages,-ages],1)),'cosine':check(np.stack([cos,cos],1))}
log(stage='pooled',controls=controls)
for arm in CFG['arms']:
    dst=OD/arm;dst.mkdir(exist_ok=True)
    torch.manual_seed(42);rng=np.random.default_rng(42)
    features={'E1':[on],'E2':[X,on],'E3':[X,on],'E4':[age],'E5':[X,on]}[arm]
    if arm in ('E3','E5'):features.append(X*on)
    if arm=='E5':features.append(age)
    Z=torch.cat(features,1) if len(features)>1 else features[0]
    del features
    net=nn.Linear(Z.shape[1],2).cuda()
    if arm=='E4':
        nn.init.zeros_(net.weight);nn.init.zeros_(net.bias)
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    rank=-1
    for epoch in range(1,101):
        if time.time()>m.rd(OUT/'BUDGET.json')['deadline']-50:raise TimeoutError()
        for ids,pos in batches(tr.records,rng.permutation(len(tr.records)).tolist()):
            ix=torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids]),device=DEV)
            mask=risk[ix];z=net(Z[ix])
            loss=((F.binary_cross_entropy_with_logits(z,label[ix],reduction='none')*mask).sum(0)/mask.sum(0).clamp_min(1)).sum()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            rates=net(Z[N:]).double().sigmoid().cpu().numpy()
            key=sum(stats(vy,vc,vm,rates))/2
            if key>rank:
                rank=key;pick=epoch
                train=stats(ty,tc,tm,net(Z[:N]).double().sigmoid().cpu().numpy())
                m.atomic_torch(dst/'best.pt',net.state_dict())
                snap(dst/'val.npz',position_id=va.keys,y=vy,c=vc,events=rates)
        m.atomic_torch(dst/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,pick=pick,rank=rank,rng=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        log(stage=arm,epoch=epoch,pick=pick)
        if epoch-pick>=10:break
    results[arm]=load(dst/'val.npz')
    results[arm].update(train=train,sha=m.sha(dst/'val.npz'),epoch=pick,trained=epoch)
    log(stage='complete',arm=arm,metrics=results[arm]['val'])
    write(OD/'partial.json',results)
    del Z
def counts(mask,tag):
    return [[int(sub.sum()),int(tag[sub].sum())] for sub in (mask,mask&(ages==1),mask&(ages>1))]
write(OD/'result.json',dict(domain=dom,layer=int(layer),train=N,val=len(vc),counts=[counts(vm[0],1-vc),counts(vm[1],vc)],results=results,controls=controls,identity=inp.proof[-1]))
log(stage='DONE')
