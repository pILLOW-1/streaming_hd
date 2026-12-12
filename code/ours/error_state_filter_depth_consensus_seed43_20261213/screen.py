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
    arrs=[];ranks=[]
    for l in range(1,65):
        f=base/('layer_%02d'%l)
        rec=rd(f/'DONE.json')
        assert rec['layer']==l and rec['domain']==dom and sha(f/'val.npz')==rec['val_prediction_sha256']
        with np.load(f/'val.npz',allow_pickle=False) as arr:
            assert np.array_equal(arr['position_id'],ids) and np.array_equal(arr['y'],y) and np.array_equal(arr['c'],c)
            t,u,_=arr['probability'].astype(float).T
        arrs.append([t,t+u])
        ranks.append([rec['metrics'][name+'_AUROC'] for name in ('step','prefix')])
    x=np.array(arrs)
    assert np.isfinite(x).all() and np.min(x)>=0 and x.max()<1.00001
    r=np.array(ranks)
    top=lambda z:np.argsort(-z,kind='stable')[:8]
    ix=top(r.mean(1));l=np.arange(1,65)
    out['scores']={};out['top']=(ix+1).tolist()
    def score(name,t,v):
        assert (v>=t-1e-6).all() and np.isfinite(v).all()
        out['scores'][name]=[auc(t,y,h),auc(v,c,h)]
    for name,idx in [('Local',abs(l-frozen['layer'])<=2),('Wide',abs(l-frozen['layer'])<=8),('Late',l>=33),('Top',ix)]:
        score(name,*x[idx].mean(0))
    cond=((x[:,1]-x[:,0])/np.maximum(1-x[:,0],1e-7)).clip(0,1)
    sig=lambda z:1/(1+np.exp(-z))
    t=sig(logit(x[ix,0]).mean(0))
    score('Odds',t,t+(1-t)*sig(logit(cond[ix]).mean(0)))
    t=x[top(r[:,0]),0].mean(0)
    score('Split',t,t+(1-t)*cond[top(r[:,1])].mean(0))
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
