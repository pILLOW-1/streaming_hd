from pathlib import Path
import sys,json,numpy as np
root=Path('/workspace/qwen_relation/results/error_state_filter_temporal_kernel_train_seed43_20261213')
def score(x,y,neg,w):
    ix=np.argsort(x)
    val=x[ix]
    left=np.searchsorted(val,x[y],'left')
    right=np.searchsorted(val,x[y],'right')
    count=np.r_[0,np.cumsum((neg*w)[ix])]
    return 50*((count[left]+count[right])@w[y])/(w[y].sum()*count[-1])
d=sys.argv[1]
out={}
for seed in range(4317,4320):
    result={}
    for name in ['base','balanced','recent','both']:
        with np.load(root/(d+str(seed)+name+'.audit.npz'),allow_pickle=False) as a:
            ids,q,p,y,c=[a[k] for k in ['position_id','q','p','y','c']]
        if name=='base':
            ref=(ids,y,c)
            groups=[r.rsplit(':',1)[0] for r in ids]
            first=np.r_[True,np.array(groups[1:])!=np.array(groups[:-1])]
            g=np.cumsum(first)-1;n=np.bincount(g)
            assert len(n)==len(set(groups)) and len(set(ids))==len(ids)
            h=np.concatenate([np.maximum.accumulate(np.r_[False,v[:-1]]) for v in np.split(c,np.cumsum(n)[:-1])])
            assert not (y & ~c).any()
            out[seed]=dict(share=float(y.sum()/c.sum()),results=result)
        assert all(np.array_equal(a,b) for a,b in zip(ref,(ids,y,c)))
        w=np.ones(len(c))
        r=result[name]=dict(original=[[float(score(x,t,mask,w)) for mask in [~t,~t&~h,~t&h]] for x,t in [(q,y),(p,c)]])
        neg=~c&h
        for key,pos in [('new',y),('old',c&~y)]:
            total=int(pos.sum()*neg.sum())
            wins=score(p,pos,neg,w)*total
            same=0;hits=0.
            for sl in np.split(np.arange(len(c)),np.cumsum(n)[:-1]):
                cnt=int(pos[sl].sum()*neg[sl].sum())
                if cnt:
                    same+=cnt;hits+=cnt*score(p[sl],pos[sl],neg[sl],w[sl])
            r[key]=[wins/total,hits/same if same else None,(wins-hits)/(total-same),same,total]
        a=out[seed]['share']
        assert abs(a*r['new'][0]+(1-a)*r['old'][0]-r['original'][1][2])<1e-6
print(json.dumps({d:out},allow_nan=False))
