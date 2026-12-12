from pathlib import Path
import sys,json,numpy as np
root=Path('/workspace/qwen_relation/results/error_state_filter_recursive_split_heads_train_seed43_20261213')
def score(x,y,neg,w):
    ix=np.argsort(x)
    val=x[ix]
    left=np.searchsorted(val,x[y],'left')
    right=np.searchsorted(val,x[y],'right')
    count=np.r_[0,np.cumsum((neg*w)[ix])]
    return 50*((count[left]+count[right])@w[y])/(w[y].sum()*count[-1])
def loo(x,y,g,n):
    def wins(a,b):
        b=np.sort(b)
        return (b.searchsorted(a,'left')+b.searchsorted(a,'right'))*.5
    total=wins(x[y],x[~y])
    pw=np.bincount(g[y],weights=total,minlength=len(n))
    nw=np.bincount(g[~y],weights=y.sum()-wins(x[~y],x[y]),minlength=len(n))
    same=[];start=0
    for count in n:
        sl=slice(start,start+count);start+=count
        same.append(wins(x[sl][y[sl]],x[sl][~y[sl]]).sum())
    pos=np.bincount(g[y],minlength=len(n))
    return 100*(total.sum()-pw-nw+same)/((y.sum()-pos)*((~y).sum()-n+pos))
d=sys.argv[1]
out={}
for seed in range(4314,4317):
    result={}
    for name in ['base','surprise','split','event']:
        with np.load(root/(d+str(seed)+name+'.audit.npz'),allow_pickle=False) as a:
            ids,q,p,y,c=[a[k] for k in ['position_id','q','p','y','c']]
        if name=='base':
            ref=(ids,y,c)
            groups=[r.rsplit(':',1)[0] for r in ids]
            first=np.r_[True,np.array(groups[1:])!=np.array(groups[:-1])]
            g=np.cumsum(first)-1;n=np.bincount(g)
            assert len(n)==len(set(groups)) and len(set(ids))==len(ids)
            trim=np.argsort(-n,kind='stable')[:int(np.ceil(.05*len(n)))]
            keep=~np.isin(g,trim)
            h=np.concatenate([np.maximum.accumulate(np.r_[False,v[:-1]]) for v in np.split(c,np.cumsum(n)[:-1])])
            base=loo(p,c,g,n)
            out[seed]=dict(count=len(n),share=float(1-keep.mean()),max_length=int(n.max()),results=result)
        assert all(np.array_equal(a,b) for a,b in zip(ref,(ids,y,c)))
        delta=loo(p,c,g,n)-base
        r=result[name]=dict(range=[float(delta.min()),float(delta.max())])
        for key,w in [('original',np.ones(len(c))),('balanced',1./n[g]),('trimmed',keep.astype(float))]:
            r[key]=[[float(score(x,t,mask,w)) for mask in [~t,~t&~h,~t&h]] for x,t in [(q,y),(p,c)]]
print(json.dumps({d:out},allow_nan=False))
