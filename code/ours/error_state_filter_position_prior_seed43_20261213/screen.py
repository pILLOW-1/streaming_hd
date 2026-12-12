import sys,json,hashlib
from pathlib import Path
import numpy as np

def rd(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def logit(x):
    x=np.clip(x,1e-7,1-1e-7)
    return np.log(x)-np.log1p(-x)
def auc(x,y,h):
    a=np.sort(x[y]);v=x[~y]
    z=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    return [float(k*100) for k in (z.mean(),z[~h[~y]].mean(),z[h[~y]].mean())]
def run(dom,root,plan):
    rows=[r for r in plan['domains'][dom]['records'] if r['split']=='val']
    lens=[len(r['retained_original_step_ids']) for r in rows]
    ids=[r['sample_id']+':'+str(j) for r in rows for j in r['retained_original_step_ids']]
    y,c=[np.array([v for r in rows for v in r[key]],bool) for key in ['step_hallucination','prefix_hallucination']]
    h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in rows]).astype(bool)
    base=root/dom/'CurrentStepFilterWD1e2'
    frozen=rd(base/'FROZEN.json')
    leaf=base/('layer_%02d'%frozen['layer'])
    assert frozen['domain']==dom and sha(leaf/'val.npz')==frozen['val_prediction_sha256']
    with np.load(leaf/'val.npz',allow_pickle=False) as arr:
        assert np.array_equal(arr['position_id'],ids) and np.array_equal(arr['y'],y) and np.array_equal(arr['c'],c)
        rho=arr['rho'].astype(float)
        q,u,_=arr['probability'].astype(float).T
    p=q+u

    assert len(set(ids))==sum(lens)==len(p)
    out=dict(layer=frozen['layer'],positions=len(p),pin=frozen['val_prediction_sha256'],base=[auc(q,y,h),auc(p,c,h)])
    for i,t in enumerate(('step','prefix')):
        assert abs(out['base'][i][0]-100*frozen['metrics'][t+'_AUROC'])<.001
    def bins(lens):
        pos=np.concatenate([np.arange(1,n+1) for n in lens])
        return pos,np.floor(2*np.log2(pos)).astype(int)
    pos,b=bins(lens)
    train=[r for r in plan['domains'][dom]['records'] if r['split']=='train']
    _,tb=bins([len(r['retained_original_step_ids']) for r in train])
    ty,tc=[np.array([v for r in train for v in r[key]],bool) for key in ['step_hallucination','prefix_hallucination']]
    th=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in train]).astype(bool)
    def offset(target,mask):
        mu=target[mask].mean()
        counts=lambda m:np.bincount(tb[m],minlength=max(b.max(),tb.max())+1)
        rate=(counts(target&mask)+256*mu)/(counts(mask)+256)
        return logit(rate[b])-logit(mu)
    dq=offset(ty,np.ones_like(ty))
    dp=offset(tc,th&~ty)
    carry=u/np.maximum(1-q,1.e-9)
    out['scores']={};out['pairs']={}
    sig=lambda a:1/(1+np.exp(-a))
    def pairs(v):
        start=0;win=0;cnt=0
        for size in lens:
            sl=slice(start,start+size);start+=size
            plus=np.sort(v[sl][c[sl]]);minus=v[sl][~c[sl]&h[sl]]
            total=len(plus)*len(minus);cnt+=total
            win+=total-.5*(plus.searchsorted(minus,'left')+plus.searchsorted(minus,'right')).sum()
        allpairs=c.sum()*(~c&h).sum()
        return [float(100*win/cnt),float((auc(v,c,h)[2]*allpairs-100*win)/(allpairs-cnt)),int(cnt),int(allpairs)]
    out['pairs']['WD']=pairs(p)
    for name,aq,ap in [('Carry',0,.5*dp),('Joint',.5, .5*dp),('Full',1,dp),('Reverse',-.5,-.5*dp),('Remove drift',0,-.5*np.log(pos)),('Weak drift',0,-.25*np.log(pos))]:
        t=sig(logit(q)+aq*dq) if aq else q
        v=t+(1-t)*np.where(carry>0,sig(logit(carry)+ap),0.)
        assert (v>=t).all() and np.isfinite(v).all()
        out['scores'][name]=[auc(t,y,h),auc(v,c,h)]
        out['pairs'][name]=pairs(v)
    return out
if __name__=='__main__':
    cetus=Path('/shared/homes/u26487468/agent_uncertainty_quantification')
    if sys.argv[1]=='cetus':
        root=cetus/'experiments/streaming_hd/runs/error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209/checkpoints'
        f=cetus/'workspaces/streaming_hd/ours/error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209/code/SPLIT.json'
        assert sha(f)=='eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2'
        domains=['Math','Multi-hop']
    else:
        root=Path('/workspace/qwen_relation/results/error_state_filter_current_step_wd1e2_seed43_20261209')
        f=Path('/workspace/streaming_hd/ours/error_state_filter_delta_joint64_seed43_20261212/SPLIT.json')
        assert sha(f)=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124'
        domains=[sys.argv[1]]
    result={d:run(d,root,rd(f)) for d in domains}
    if sys.argv[1]=='cetus':
        print(json.dumps(result,allow_nan=False))
    else:print(json.dumps(result,allow_nan=False))
