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
def partition(x,y,h,lens,eligible):
    pos=y&eligible
    neg=(~y)&h&eligible
    def wins(a,b):
        a=np.sort(a)
        return int(2*len(a)*len(b)-a.searchsorted(b,'left').sum()-a.searchsorted(b,'right').sum())
    w=wins(x[pos],x[neg]); n=int(pos.sum()*neg.sum())
    same=sw=lo=0
    each=[]
    for size in lens:
        sl=slice(lo,lo+size);lo+=size
        a=x[sl][pos[sl]];b=x[sl][neg[sl]]
        if not (len(a) and len(b)):continue
        k=len(a)*len(b)
        z=wins(a,b)
        each.append(50*z/k)
        same+=k;sw+=z
    assert 0<same<n and 0<=sw<=2*same and 0<=w-sw<=2*(n-same)
    both=50*w/n;within=50*sw/same;across=50*(w-sw)/(n-same)
    assert abs((within*same+across*(n-same))/n-both)<1e-8
    return dict(all=both,within=within,across=across,macro=float(np.mean(each)),trajectories=len(each),pairs=n,same=same)
def update(q,p,lens):
    # Causal reference: subtract the recent typical level only after strong earlier evidence.
    a=logit(p);b=logit(q)
    ref=np.zeros_like(a);peak=np.zeros_like(a)
    i=0
    for n in lens:
        level=hi=0.
        for j in range(i,i+n):
            ref[j]=level;peak[j]=hi
            level+=.15*(np.arcsinh(8*p[j])-level)
            hi=max(.95*hi,p[j])
        i+=n
    def sig(x):return 1/(1+np.exp(-x))
    return [(q,p)]+[(sig(b-v*ref*peak),np.maximum(sig(b-v*ref*peak),sig(a-v*ref*peak))) for v in [.5,1.]]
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
        q,u,_=arr['probability'].astype(float).T
    p=q+u

    assert len(set(ids))==sum(lens)==len(p)
    out=dict(layer=frozen['layer'],positions=len(p),pin=frozen['val_prediction_sha256'],base=[auc(q,y,h),auc(p,c,h)])
    for i,t in enumerate(('step','prefix')):
        assert abs(out['base'][i][0]-100*frozen['metrics'][t+'_AUROC'])<.001
    out['parts']={}
    for name,score,t,eligible,i in [('step',q,y,np.ones_like(y),0),('prefix',p,c,np.ones_like(c),1),('clean',p,c,~y,None)]:
        u=partition(score,t,h,lens,eligible)
        if i is not None:assert abs(u['all']-out['base'][i][2])<1e-7
        out['parts'][name]=u
    out['variants']=[[auc(q1,y,h),auc(p1,c,h)] for q1,p1 in update(q,p,lens)]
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
