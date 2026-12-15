import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/transition_shaping_science_seed43_20261215')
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
Y=torch.tensor(ty,device=DEV);C=torch.tensor(tc,device=DEV)
ends=np.r_[np.flatnonzero(ts),N];lens=np.diff(np.r_[np.flatnonzero(vs),len(vc)]).tolist()
assert len(ends)==len(tr.records)+1
assert not any((vm[0]|vm[1]) & vs)
D=X-X.roll(1,0)
D[torch.as_tensor(np.r_[ts,vs],device=DEV)]=0
groups=np.repeat(np.arange(len(tr.records)),np.diff(ends))
G=torch.tensor(groups,device=DEV)
risk=torch.tensor(np.stack(tm,1),device=DEV)
label=torch.stack([1-C,C],1).float()
pools=[torch.tensor(np.flatnonzero(mask),device=DEV) for mask in tm]
def paired(net,gen):
    # Independent TRAIN pairs for both event types. All eligible steps have equal sampling probability.
    ix=torch.stack([pool[torch.randint(len(pool),(128,),device=DEV,generator=gen)] for pool in pools])
    ids=G[ix]; lab=torch.stack([label[ix[j],j] for j in range(2)])
    v=F.normalize(net.proj(D[ix]),dim=-1)
    scores=(v@v.transpose(1,2))/CFG['temperature']
    allowed=ids[:,:,None]!=ids[:,None,:]
    positive=allowed & (lab[:,:,None]==lab[:,None,:])
    n=positive.sum(-1)
    logp=F.log_softmax(scores.masked_fill(~allowed,-1e6),-1)
    return -((logp*positive).sum(-1)/n.clamp_min(1)).sum()/(n>0).sum().clamp_min(1)
class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        if arm.startswith('E4'):
            self.step=nn.Linear(5120,1)
            self.local=nn.Linear(5120,2)
        if arm not in ('E0','E1'):self.proj=nn.Linear(5120,64,bias=False)
        self.head=nn.Linear(5120 if arm in ('E0','E1') else 64,2,bias=not arm.startswith('E4'))
    def forward(self,i):
        if self.arm=='E0':return self.head(X[i])
        if self.arm=='E1':return self.head(D[i])
        rates=self.head(F.normalize(self.proj(D[i]),dim=1))
        if not self.arm.startswith('E4'):return rates
        return torch.cat([self.step(X[i]),self.local(X[i])+rates],1)
def stats(y,c,masks,rates):
    return [auc(1-c[masks[0]],rates[masks[0],0]),auc(c[masks[1]],rates[masks[1],1])]
def strata(d,start,c,masks,rates):
    # Conditional concordance, matching within prior-state run length, current position and token count bins.
    pos=np.arange(len(c))-np.maximum.accumulate(np.where(start,np.arange(len(c)),0))
    change=start|(c!=np.roll(c,1))
    age=np.arange(len(c))-np.roll(np.maximum.accumulate(np.where(change,np.arange(len(c)),0)),1)
    bins=lambda a:np.floor(np.log2(np.maximum(1,a))).astype(int)
    key=bins(age)*10000+bins(pos+1)*100+bins(d)
    out=[]
    for j,mask in enumerate(masks):
        concord=pairs=used=0
        for k in np.unique(key[mask]):
            hit=mask&(key==k);y=c[hit] if j else 1-c[hit]
            n=int(y.sum()*(len(y)-y.sum()))
            if n:
                concord+=n*roc_auc_score(y,rates[hit,j]);pairs+=n;used+=len(y)
        out.append([round(100*concord/pairs,4),pairs,used])
    return out
best={}
log(stage='pooled',N=N,events=[[int(mask.sum()),int(target[mask].sum())]for mask,target in zip(tm,[1-tc,tc])])
for arm in CFG['arms']:
    torch.manual_seed(42)
    gen=torch.Generator(device=DEV).manual_seed(42)
    net=Model(arm).cuda()
    joint=arm.startswith('E4')
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(42);rank=None
    dst=OD/arm;dst.mkdir(exist_ok=True)
    for epoch in range(1,101):
        if time.time()>m.rd(OUT/'BUDGET.json')['deadline']-50:raise TimeoutError()
        for ids,pos in batches(tr.records,rng.permutation(len(tr.records)).tolist()):
            ix=torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids]),device=DEV)
            z=net(ix)
            if joint:
                ls=np.diff(ends)[ids].tolist()
                out=_NativeFilter.apply(z.double(),ls)
                loss=marginal_bce(out[:,:2],Y[ix],C[ix])
            else:
                mask=risk[ix]
                loss=((F.binary_cross_entropy_with_logits(z,label[ix],reduction='none')*mask).sum(0)/mask.sum(0).clamp_min(1)).sum()
            if arm in ['E3','E4']:loss=loss+CFG['weight']*paired(net,gen)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            val=net(slice(N,None)).double()
            if joint:
                data=_NativeFilter.apply(val,lens).cpu().numpy()
                arr=probability_array(data[:,:2]);rates=data[:,2:]
                key=m.a2.rank(m.a2.val_stats(va,arr))
            else:
                rates=val.sigmoid().cpu().numpy();arr=np.empty((0,3))
                key=sum(stats(vy,vc,vm,rates))/2
            if rank is None or key>rank:
                rank=key;pick=epoch
                m.atomic_torch(dst/'best.pt',net.state_dict())
                train_rates=net(slice(0,N))[:,-2:].double().sigmoid().cpu().numpy()
                train=stats(ty,tc,tm,train_rates)
                snap(dst/'val.npz',probability=arr,position_id=va.keys,y=vy,c=vc,events=rates)
        m.atomic_torch(dst/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,pick=pick,rank=rank,rng=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),contrast=gen.get_state()))
        log(stage=arm,epoch=epoch,pick=pick)
        if epoch-pick>=10:break
    with np.load(dst/'val.npz',allow_pickle=False) as f:
        assert np.array_equal(f['position_id'],va.keys) and np.array_equal(f['y'],vy) and np.array_equal(f['c'],vc)
        rates=f['events'];assert np.isfinite(rates).all()
        events=stats(vy,vc,vm,rates)
        for j,mask in enumerate(vm):
            a=rates[mask,j];y=vc[mask] if j else 1-vc[mask];pos=a[y==1];neg=np.sort(a[y==0])
            assert abs(50*(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/len(neg)-events[j])<.0001
        results[arm]=dict(train=train,repair=events[0],reentry=events[1],matched=strata(step_len[N:],vs,vc,vm,rates))
        if joint:
            arr=f['probability'];q=arr[:,0];pred=arr[:,:2].sum(1)
            results[arm].update(metrics(*rates.T),step=auc(vy,q))
            assert abs(auc(vc,pred)-results[arm]['overall'])<.0001
        best[arm]=dict(epoch=pick,trained=epoch,sha=m.sha(dst/'val.npz'))
    log(stage='complete',arm=arm,metrics=results[arm])
    write(OD/'partial.json',dict(results=results,best=best))
write(OD/'result.json',dict(domain=dom,layer=int(layer),train=N,val=len(vc),events=[[int(mask.sum()),int(target[mask].sum())]for mask,target in zip(vm,[1-vc,vc])],results=results,best=best,identity=inp.proof[-1]))
log(stage='DONE')

