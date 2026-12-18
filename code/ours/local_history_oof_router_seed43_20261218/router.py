from worker import *
from events import Events,block
from local_model import StateModel
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
import hashlib
cfg=m.rd(HERE/'config.json')
d=sys.argv[1]
dep=cfg['layers'][d]
info=cfg['experts'][d]
root=ROOT/d
root.mkdir(exist_ok=True,parents=True)
lock=(root/'fit.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=m.rd(ROOT/'BUDGET.json')['deadline']-90
m.setup()
def log(*a):print(d,*a,flush=True)
def lens(t):return [len(r['retained_original_step_ids']) for r in t.records]
def bounds(t):return np.r_[0,np.cumsum(lens(t))]
def idx(t,ids):
    ends=bounds(t)
    return np.concatenate([np.arange(ends[i],ends[i+1])for i in ids])
def saved(t,part):
    outs=[]
    for k in ('local','history'):
        path,pin=info[part][k];p=ROOT.parent/path
        assert m.sha(p)==pin
        with np.load(p,allow_pickle=False)as z:
            for col,v in [('position_id',t.keys),('y',t.y),('c',t.c)]:assert np.array_equal(z[col],v)
            a=z['probability']
            assert np.isfinite(a).all() and a.min()>=0 and np.allclose(a.sum(1),1)
            outs.append(a)
    l,h=outs
    assert np.array_equal(l[:,0],h[:,0])
    return np.column_stack([l[:,0],l[:,:2].sum(1),h[:,:2].sum(1)])
def fit_fold(f,train,hold,t,rows):
    fp=root/f'fold{f}.npz'
    if fp.is_file():
        with np.load(fp)as z:
            assert np.array_equal(z['hold'],hold) and np.array_equal(z['train'],train)
            return z['pred']
    y=torch.tensor(t.y,device='cuda',dtype=torch.double)
    c=torch.tensor(t.c,device='cuda',dtype=torch.double)
    q=None
    @torch.no_grad()
    def predict(ids,local):
        out=[]
        for ix,_ in batches(t.records,ids):
            b=block(rows,ix)
            out.append(net.forward_batch_events(*b)[:,:2].double() if local else net(b,q[idx(t,ix)]))
        return torch.cat(out)
    for kind in ['local','history']:
        local=kind=='local'
        torch.manual_seed(42)
        net=(StateModel(5120) if local else Events('E2')).cuda()
        opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
        rng=np.random.default_rng(42)
        path=root/f'{f}_{kind}.pt'
        start=0
        if path.exists():
            obj=torch.load(path,map_location='cpu',weights_only=False)
            net.load_state_dict(obj['net']);opt.load_state_dict(obj['opt'])
            rng.bit_generator.state=obj['rng'];start=obj['epoch']
        for epoch in range(start,info[kind]):
            if time.time()>deadline:sys.exit(2)
            net.train()
            for ids,_ in batches(t.records,rng.permutation(train).tolist()):
                ix=idx(t,ids);b=block(rows,ids)
                opt.zero_grad(set_to_none=True)
                if local:
                    out=net.forward_batch_events(*b)[:,:2]
                    loss=marginal_bce(out,y[ix],c[ix])
                else:
                    out=net(b,q[ix])
                    loss=F.binary_cross_entropy(out[:,1],c[ix])
                assert torch.isfinite(loss)
                loss.backward();opt.step()
            m.atomic_torch(path,dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,epoch=epoch+1))
            log(f,kind,epoch+1)
        net.eval()
        if local:
            localpred=predict(list(range(len(rows))),True)
            q=localpred[:,0].detach()
        else:
            h=predict(hold.tolist(),False)
    pred=torch.cat([localpred[idx(t,hold)],h[:,1:]],1).cpu().numpy()
    snap(fp,train=train,hold=hold,pred=pred)
    return pred
def oof(t,rows):
    out=np.full((len(t.y),3),np.nan)
    groups=np.asarray(t.group)
    if groups.ndim==0:groups=np.asarray([r.get('question_id',r['sample_id']) for r in t.records])
    if len(groups)!=len(rows):
        assert len(groups)==len(t.y)
        groups=groups[bounds(t)[:-1]]
    for f,(tr,ho) in enumerate(GroupKFold(3).split(rows,groups=groups)):
        assert not set(groups[tr])&set(groups[ho])
        i=idx(t,ho)
        assert np.isnan(out[i]).all()
        out[i]=fit_fold(f,tr,ho,t,rows)
    assert np.isfinite(out).all()
    return out

def features(t,rows,out):
    parts=[]
    for e,v in zip(rows,np.split(out,bounds(t)[1:-1])):
        z=torch.as_tensor(v,device=e.device,dtype=torch.float32)
        prev=F.pad(z[:-1],(0,0,1,0))
        mean=F.pad(e.double().cumsum(0)[:-1],(0,0,1,0))/torch.arange(len(e),device=e.device).clamp_min(1)[:,None]
        mean=mean.float()
        a,b=F.normalize(e),F.normalize(mean)
        parts.append(torch.cat([z,prev,z[:,2:3]-z[:,1:2],(a*b).sum(1,keepdim=True),a,b],1))
    return torch.cat(parts)
def metrics(t,s):
    return [float(roc_auc_score(t.c,s)),float(average_precision_score(t.c,s)),-float(log_loss(t.c,s))]
def summary(t,s):
    assert len(set(t.keys))==len(t.y)==len(s)
    assert np.array_equal(t.keys,[r['sample_id']+':'+str(i) for r in t.records for i in r['retained_original_step_ids']])
    history=np.concatenate([np.maximum.accumulate(np.r_[0,np.array(r['prefix_hallucination'])[:-1]]) for r in t.records]).astype(bool)
    def score(y,x):
        pos=x[y==1];neg=np.sort(x[y==0])
        a=roc_auc_score(y,x)
        assert abs(a-(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/(2*len(neg)))<1e-9
        return float(a)
    result={}
    for name,y,x in [('step',t.y,s[:,0]),('local',t.c,s[:,1]),('history',t.c,s[:,2]),('equal',t.c,s[:,1:3].mean(1)),('router',t.c,s[:,3])]:
        assert np.isfinite(x).all() and np.all(x>=s[:,0]-2e-6) and np.all(x<=1.000002)
        result[name]=[score(y[mask],x[mask])for mask in [np.ones(len(y),bool),(y==1)|~history,(y==1)|history]]
    return result
def route(net,x,out):
    with torch.no_grad():
        g=net(x).flatten().sigmoid().cpu().numpy().astype(float)
    return np.column_stack([out,(1-g)*out[:,1]+g*out[:,2],g])
def fit(t,va,rows,vr):
    o=oof(t,rows);v=saved(va,'val')
    x=features(t,rows,o);xv=features(va,vr,v)
    torch.manual_seed(42)
    net=torch.nn.Linear(x.shape[1],1).cuda()
    torch.nn.init.zeros_(net.weight);torch.nn.init.zeros_(net.bias)
    opt=torch.optim.Adam(net.parameters(),lr=.01,weight_decay=.0001)
    win=((o[:,2]-o[:,1])*(2*t.c.astype(float)-1)>0).astype(float)
    weight=np.abs(o[:,2]-o[:,1])
    w=torch.as_tensor(weight/weight.sum(),device='cuda',dtype=torch.float32)
    target=torch.as_tensor(win,device='cuda',dtype=torch.float32)
    best=None
    for epoch in range(1,101):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(net(x).flatten(),target,weight=w,reduction='sum')
        assert torch.isfinite(loss)
        loss.backward();opt.step()
        s=route(net,xv,v);rank=metrics(va,s[:,3])
        if best is None or rank>best['rank']:
            m.atomic_torch(root/'router.pt',net.state_dict())
            best=dict(epoch=epoch,rank=rank,features=x.shape[1],layer=dep)
            snap(root/'val.npz',s=s,position_id=va.keys,y=va.y,c=va.c)
        elif epoch-best['epoch']>=10:break
    best.update(weights_sha=m.sha(root/'router.pt'),val_sha=m.sha(root/'val.npz'))
    write(root/'frozen.json',best)
    log('frozen',best)
if (root/'accepted.json').exists():sys.exit()
if not (root/'frozen.json').exists():
    inputs=Inputs(d,dep,['train','val'])
    tr,va=inputs.data['train'],inputs.data['val']
    assert not set(tr.group)&set(va.group)
    write(root/'proof.json',inputs.proof)
    fit(tr,va,inputs.rows['train'],inputs.rows['val'])
    del inputs
best=m.rd(root/'frozen.json')
assert m.sha(root/'router.pt')==best['weights_sha'] and m.sha(root/'val.npz')==best['val_sha']
if not (root/'test.npz').exists():
    assert time.time()<deadline and not (root/'TEST_STARTED').exists()
    te=Inputs(d,dep,['test']);t=te.data['test']
    assert not (set(m.Dataset(d,'train').group)|set(m.Dataset(d,'val').group))&set(t.group)
    z=saved(t,'test')
    x=features(t,te.rows['test'],z)
    net=torch.nn.Linear(best['features'],1).cuda()
    net.load_state_dict(torch.load(root/'router.pt',map_location='cuda',weights_only=True))
    (root/'TEST_STARTED').open('x').close()
    result=route(net.eval(),x,z)
    snap(root/'test.npz',s=result,position_id=t.keys,y=t.y,c=t.c)
receipt=dict(domain=d,selection=best,test_sha=m.sha(root/'test.npz'),model_replays=0)
for part in ['val','test']:
    t=m.Dataset(d,part)
    with np.load(root/(part+'.npz'))as f:
        for key,x in [('position_id',t.keys),('y',t.y),('c',t.c)]:assert np.array_equal(f[key],x)
        s=f['s']
        assert np.array_equal(s[:,:3],saved(t,part)) and np.allclose(s[:,3],s[:,1]+s[:,4]*(s[:,2]-s[:,1]))
        receipt[part]=summary(t,s)
        receipt[part+'_n']=len(s)
assert abs(best['rank'][0]-receipt['val']['router'][0])<1e-9
write(root/'accepted.json',receipt)
log('accepted',receipt['test'])
