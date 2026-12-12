"""Group cross-fitting with causal prediction history, trained on TRAIN only."""
from worker import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from scipy.special import expit
import worker

def spans(d,k):
    z=m.Dataset(d,k)
    lookup={}
    if d!='Science':
        for split in ('train','val','test'):
            f=Path('/workspace/qwen_relation/indexes/qwen_c18_frozen_history_20261114')/f'{d}.{split}.json'
            lookup.update({r['sample_id']:r['step_token_spans'] for r in m.rd(f)['rows']})
    result=[]
    for r in z.records:
        seq=r['all_spans'] if d=='Science' else lookup[r['sample_id']]
        result.extend([seq[j][1]-seq[j][0] for j in r['retained_original_step_ids']])
    assert len(result)==len(z.y) and min(result)>0
    return np.array(result)

def temporal(v,lens,lengths):
    out=[]
    i=0
    for n in lens:
        x=v[i:i+n]
        length=lengths[i:i+n,None]
        pos=np.arange(n)[:,None]
        i+=n
        a=[x,length,pos,np.cumsum(length,axis=0),length*(pos+1)/length.cumsum(0)]
        shift=lambda y:np.vstack((np.zeros_like(y[:1]),y[:-1]))
        a.extend([shift(x),x-shift(x),shift(np.maximum.accumulate(x,axis=0)),shift(x.cumsum(0))/np.maximum(pos,1)])
        q=expit(x[:,0:1])
        a.extend([shift(q.cumsum(0)),shift(np.maximum.accumulate(q,axis=0)),shift(1-(1-q).cumprod(0))])
        for decay in (.5,.9,.98):
            buf=np.empty_like(x)
            buf[0]=0
            for t in range(1,n):buf[t]=decay*buf[t-1]+(1-decay)*x[t-1]
            a.extend([buf,x-buf])
        out.append(np.concatenate(a,axis=1))
    return np.concatenate(out)

def train_fold(x,y,itr,iev,z):
    tr=torch.as_tensor(itr,device='cuda')
    val=torch.as_tensor(iev,device='cuda')
    a=x.index_select(0,tr).float()
    sd,mu=torch.std_mean(a,0)
    del a
    f=((x.float()-mu)/sd.clamp_min(1e-4)).clamp(-8,8)
    w=torch.zeros((x.shape[1],2),device='cuda',requires_grad=True)
    b=torch.zeros(2,device='cuda',requires_grad=True)
    opt=torch.optim.Adam([w,b],lr=.001,weight_decay=.01)
    g=torch.Generator(device='cuda').manual_seed(42)
    outs=[]
    for e in range(1,11):
        for ix in tr[torch.randperm(len(tr),generator=g,device='cuda')].split(256):
            opt.zero_grad(set_to_none=True)
            pred=f.index_select(0,ix)@w+b
            loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,y.index_select(0,ix))
            loss.backward()
            opt.step()
        if e in (1,3,6,10):
            with torch.no_grad():
                v=((z.float()-mu)/sd.clamp_min(1e-4)).clamp(-8,8)
                outs.append((torch.cat([f.index_select(0,val),v])@w+b).cpu().numpy())
                del v
    return np.concatenate(outs,1)

def representation(d,parts,l):
    x,lens,y=parts['train',d]
    z,vlens,_=parts['val',d]
    ia=m.Dataset(d,'train').group
    oof=np.empty((len(x),8))
    test=[]
    for i,(tr,ev) in enumerate(GroupKFold(5).split(ia,groups=ia)):
        vv=train_fold(x,y,tr,ev,z)
        oof[ev]=vv[:len(ev)]
        test.append(vv[len(ev):])
    test=np.mean(test,0)
    cpu=L/f'{d}_oof_{l}.npz'
    np.savez(cpu,oof=oof,val=test,y=y.cpu().numpy(),train_lengths=spans(d,'train'),val_lengths=spans(d,'val'),lens=lens,vlens=vlens)
    print(d,'crossfit done',flush=True)

def evaluate(l):
    data={}
    for d in D:
        a=np.load(L/f'{d}_oof_{l}.npz')
        def build(val):
            x=a['val' if val else 'oof']
            v=np.column_stack([x.reshape(-1,4,2).mean(1),x[:,0:2],x[:,-2:]])
            return temporal(v,a['vlens' if val else 'lens'],a['val_lengths' if val else 'train_lengths'])
        data[d]=(build(False),build(True),a['y'])
        z=m.Dataset(d,'val')
        labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    results={}
    for mode in ['local']:
        for fitd in D:
            ds=[fitd]
            x=np.concatenate([data[d][0] for d in ds])
            y=np.concatenate([data[d][2] for d in ds])
            for leaves in (7,19):
                models=[]
                for task in (0,1):
                    model=HistGradientBoostingClassifier(learning_rate=.08,max_iter=100,min_samples_leaf=80,max_leaf_nodes=leaves,l2_regularization=5,early_stopping=False,random_state=42)
                    models.append(model.fit(x,y[:,task]))
                for d in ds:
                    v=data[d][1]
                    base=v[:,:2]
                    results.setdefault('fold_mean',{})[d]=metrics(base,d)
                    for e in (30,100):
                        logits=np.column_stack([next(y for j,y in enumerate(clf.staged_decision_function(v),1) if j==e) for clf in models])
                        for alpha in (.5,1):
                            key=f'{mode}_{leaves}_{e}_{alpha}'
                            results.setdefault(key,{})[d]=metrics(alpha*logits+(1-alpha)*base,d)
                print(mode,fitd,leaves,flush=True)
                (R/f'cross_{l}.json').write_text(json.dumps(results))

if __name__=='__main__':
    for _ in range(300):
        if (R/"reports/Science_val_47.json").exists():break
        time.sleep(1)
    parts=prepare(47)
    for d in D:representation(d,parts,47)
    del parts
    evaluate(47)
