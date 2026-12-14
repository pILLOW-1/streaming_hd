from base import *
from events import pool
from torch.nn.functional import binary_cross_entropy_with_logits as bce
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
layer=cfg['layers'][dom]
root=ROOT/dom
root.mkdir(exist_ok=True)
lock=(root/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
m.setup()
torch.use_deterministic_algorithms(False)
if dom=='Science':
    import source_cache
    source_cache.build(0)
inp=Inputs(dom,layer,['train','val'])
write(root/'inputs.json',inp.proof)
tr,va=inp.data['train'],inp.data['val']
assert not set(tr.group)&set(va.group)
def build(part):
    d=inp.data[part]
    assert len(set(d.keys))==len(d.keys)
    assert np.array_equal(d.keys,[r['sample_id']+':'+str(i) for r in d.records for i in r['retained_original_step_ids']])
    feats=[]; meta={l:[] for l in cfg['lags']}; base=0
    for i,r in enumerate(d.records):
        ids=r['retained_original_step_ids']
        assert all(a<b for a,b in zip(ids,ids[1:]))
        e=pool(inp.rows[part],[i])
        feats.append(e)
        c=np.asarray(r['prefix_hallucination'],int)
        y=np.asarray(r['step_hallucination'],int)
        n=len(c)
        assert len(e)==n and np.array_equal(c,d.c[base:base+n]) and np.array_equal(y,d.y[base:base+n])
        prior=c.cumsum()-c; old=y.cumsum()-y
        flips=np.r_[0,(c[1:]!=c[:-1]).cumsum()]
        for l in cfg['lags']:
            if n<=l:continue
            j=np.flatnonzero((c[:-l]>0)|(prior[:-l]>0))
            t=j+l
            truth=(flips[t]==flips[j])
            assert np.array_equal(truth,np.logical_and.reduce([c[j]==c[j+k] for k in range(1,l+1)]))
            bins=np.floor(np.log2(np.stack([j+1,prior[j]+1,old[j]+1]))).astype(int)
            meta[l].append(np.column_stack([base+j,base+t,c[j],truth,bins[0]*10000+bins[1]*100+bins[2]]))
        base+=n
    assert base==len(d.keys)
    bank=torch.cat(feats)
    assert bank.isfinite().all()
    return bank,{l:np.concatenate(v) if v else np.empty((0,5),int) for l,v in meta.items()}
def pair(y,s):
    a=np.sort(s[y==0],axis=0);b=s[y==1]
    n=len(a)*len(b)
    wins=np.array([(np.searchsorted(x,z,'left')+np.searchsorted(x,z,'right')).sum()*.5 for x,z in zip(a.T,b.T)])
    return n,wins
def auc(n,w):
    return (w/n).round(8).tolist() if n else [None]*5
def cell(l,u,rows,s):
    sel=rows[:,2]==u
    y=rows[sel,3];bins=rows[sel,4];s=s[sel]
    n,v=pair(y,s)
    if n:
        assert np.allclose(v/n,[roc_auc_score(y,a) for a in s.T],rtol=0,atol=1e-10)
    total=0;hits=np.zeros(5);covered=0
    for k in np.unique(bins):
        idx=bins==k
        count,wins=pair(y[idx],s[idx])
        if count:covered+=int(idx.sum())
        total+=count;hits+=wins
    return dict(lag=l,state='U' if u else 'R',n=len(y),stable=int(y.sum()),pairs=n,auc=auc(n,v),covered=covered,matched_pairs=total,matched=auc(total,hits))
train,tm=build('train')
val,vm=build('val')
print('POOLED',train.shape,val.shape,flush=True)
cells=[];counts={}
for l in cfg['lags']:
    assert time.time()<m.rd(ROOT/'BUDGET.json')['deadline']-90
    rows=tm[l];test=vm[l]
    counts[l]=[len(rows),int(rows[:,3].sum())]
    assert len(rows)>0
    def prepared(bank,meta):
        j,t=torch.as_tensor(meta[:,:2].copy(),device='cuda').T
        change=bank[t]-bank[j] if l==1 else torch.zeros((len(j),bank.size(1)),device='cuda')
        if l>1:
            for sl in range(0,len(j),4096):
                ids=j[sl:sl+4096]
                dest=change[sl:sl+4096]
                for k in range(1,l+1):dest.add_(bank[ids+k],alpha=1/l)
                dest.sub_(bank[ids])
        def arm_input(arm):
            if arm==1:return bank[t]
            if arm==2:return torch.cat((bank[j],bank[t]),1)
            if arm==3:return bank[t]-bank[j]
            if arm==4:return change
            return torch.cat((bank[j],bank[t],change),1)
        return arm_input
    x=prepared(train,rows)
    z=prepared(val,test)
    target=torch.tensor(rows[:,3],device='cuda',dtype=torch.float32)
    scores=[]
    for arm in range(1,6):
        a=x(arm)
        b=z(arm)
        torch.manual_seed(cfg['training_seed'])
        model=torch.nn.Linear(a.size(1),1,device='cuda')
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        for ep in range(cfg['epochs']):
            for idx in torch.randperm(len(a),device='cuda').split(cfg['batch']):
                opt.zero_grad(set_to_none=True)
                loss=bce(model(a[idx]).flatten(),target[idx])
                loss.backward()
                opt.step()
        with torch.no_grad():scores.append(model(b).flatten().cpu().numpy())
        torch.save(model.state_dict(),root/f'L{l}_D{arm}.pt')
        del a,b
    s=np.column_stack(scores)
    keys=np.asarray(va.keys,dtype=str)
    p=root/f'val_{l}.npz'
    snap(p,start=keys[test[:,0]],end=keys[test[:,1]],metadata=test,logits=s)
    with np.load(p,allow_pickle=False) as f:
        assert np.array_equal(f['start'],keys[test[:,0]]) and np.array_equal(f['end'],keys[test[:,1]])
        assert np.array_equal(f['metadata'],test) and np.array_equal(f['logits'],s) and np.isfinite(s).all()
        if l==1:assert np.allclose(s[:,2],s[:,3],atol=1e-4)
        for u in (1,0):cells.append(cell(l,u,f['metadata'],f['logits']))
    del x,z
    print('FINISHED',l,len(rows),len(test),torch.cuda.max_memory_reserved(),flush=True)
write(root/'result.json',dict(domain=dom,layer=layer,cells=cells,train=counts,test=0,verified=True))
