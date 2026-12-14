import json, os, sys, time
from pathlib import Path
REMOTE = Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
OUT = Path('/workspace/qwen_relation/results/science_selective_gate_seed43_20261214')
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
def tail(s,y):
    pos=s[y==1];neg=np.sort(s[y==0])[::-1]
    return [round(100*float(np.mean(pos>neg[int(f*len(neg))])),4) for f in [.01,.05]]
def diagnostic(a,b):
    return [tail(a[vm[0]],1-vc[vm[0]]),tail(b[vm[1]],vc[vm[1]])]
details={'WD':diagnostic(rho,eta)}
# Make a training-only holdout by group before looking at the new event scores.
groups=np.repeat(np.arange(len(tr.records)),[len(rec['retained_original_step_ids']) for rec in tr.records])
assert len(groups)==N
uniq=np.unique(groups);rng=np.random.default_rng(43)
hold=np.isin(groups,rng.permutation(uniq)[:max(1,len(uniq)//5)])
assert not set(groups[hold]) & set(groups[~hold])
X-=X[:N][torch.as_tensor(~hold,device=DEV)].mean(0)
X=F.normalize(X,dim=1)*32
prev=X.roll(1,0);prev[torch.as_tensor(np.r_[ts,vs],device=DEV)]=0.
def fit(Z,mask,labels,hard):
    ids=np.flatnonzero(mask&~hold);hids=np.flatnonzero(mask&hold)
    assert len(np.unique(labels[ids]))==2 and len(np.unique(labels[hids]))==2
    tx=Z[:N].index_select(0,torch.as_tensor(ids,device=DEV))
    hx=Z[:N].index_select(0,torch.as_tensor(hids,device=DEV))
    y=torch.tensor(labels[ids],device=DEV,dtype=torch.float)
    gen=torch.Generator(device=DEV).manual_seed(42)
    w=torch.zeros(Z.shape[1],device=DEV,requires_grad=True)
    b=torch.tensor(float(np.log(labels[ids].mean()/(1-labels[ids].mean()))),device=DEV,requires_grad=True)
    opt=torch.optim.Adam([{'params':[w],'weight_decay':.01},{'params':[b]}],lr=.001)
    best=None
    for epoch in range(1,41):
        for batch in torch.randperm(len(ids),device=DEV,generator=gen).split(512):
            lab=y[batch]
            logit=tx[batch]@w+b
            loss=F.binary_cross_entropy_with_logits(logit,lab)
            if hard:
                pos=logit[lab>0];neg=logit[lab==0]
                if len(pos) and len(neg):
                    upper=neg.topk(max(1,(len(neg)+9)//10)).values
                    loss=loss+.1*F.softplus(upper[None,:]-pos[:,None]).mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=(hx@w+b).cpu().numpy()
            quality=roc_auc_score(labels[hids],pred)
            if best is None or quality>best[0]:
                best=(quality,epoch,w.detach().clone(),b.detach().clone())
            if epoch-best[1]>=6:break
    score=(Z[N:]@best[2]+best[3]).double().sigmoid().cpu().numpy()
    return score,(hx@best[2]+best[3]).double().sigmoid().cpu().numpy(),dict(train=len(ids),held=len(hids),epoch=best[1],held_auc=float(best[0]))
fits={}
def lag(x):
    out=np.roll(x,1);out[vs]=0
    return out
def evaluate(name,a,b):
    results[name]=metrics(a,b)
    P=W=0.;pred=[]
    for i in range(len(q)):
        if vs[i]:P=W=0.
        P,W=q[i]+(1-q[i])*(P*(1-a[i])+W*b[i]),(1-q[i])*(P*a[i]+W*(1-b[i]))
        pred.append(P)
    pred=np.array(pred);last=lag(pred)
    flip=(pred>=.5)!=(last>=.5)
    stable=(vm[0]|vm[1])&(vc==lag(vc))
    event=(vm[0]|vm[1])&~stable
    z=results[name]
    z.update(stable=int(stable.sum()),events=int(event.sum()),stable_flips=int(flip[stable].sum()),correct_flips=int((flip&event&((pred>=.5)==vc)).sum()),stable_move=float(abs(pred-last)[stable].mean()),mean_r=float(a.mean()),mean_e=float(b.mean()))
    log(stage=name,**z)
evaluate('WD',rho,eta)
for rate in [.05,.1]:
    evaluate('fixed'+str(rate),rho*rate,eta*rate)
def calibrate(probs,held,rate=.05):
    def transform(x,o):
        return x/(x+(1-x)*np.exp(-o))
    lo,hi=-40,40
    for _ in range(60):
        mid=(lo+hi)/2
        if transform(held,mid).mean()<rate:lo=mid
        else:hi=mid
    return transform(probs,mid)
Z=torch.cat([X,prev],1)/2**.5
del X,prev
for scope in ['risk','all']:
    masks=tm if scope=='risk' else [~ts,~ts]
    a,ha,ra=fit(Z,masks[0],(tm[0]&(tc==0)).astype(int),False)
    b,hb,rb=fit(Z,masks[1],(tm[1]&(tc==1)).astype(int),False)
    fits[scope]=[ra,rb]
    evaluate(scope,rho*a,eta*b)
    ar,br=calibrate(a,ha),calibrate(b,hb)
    evaluate(scope+'_05',rho*ar,eta*br)
    evaluate(scope+'_rho',rho*ar,eta*.05)
    evaluate(scope+'_eta',rho*.05,eta*br)
    write(OD/'partial.json',dict(results=results,fits=fits))
write(OD/'result.json',dict(domain=dom,layer=int(layer),val=len(vc),events=[int(r.sum()) for r in vm],step=auc(vy,q),err=float(err),missing=missing,results=results,fits=fits))
log(stage='DONE')
