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
def evidence(q,p,lens):
    # Conditional persistence given no current error.
    k=np.clip((p-q)/(1-q).clip(1e-7),0,1)
    prev=np.r_[0.,p[:-1]]
    start=np.cumsum([0]+lens[:-1]);prev[start]=0
    slow=np.empty_like(p);peak=np.empty_like(p)
    for j,n in zip(start,lens):
        buf=hi=0.
        for t in range(j,j+n):
            slow[t]=buf;peak[t]=hi
            buf+=.15*(p[t]-buf);hi=max(.94*hi,q[t])
    step=logit(q)
    # Saturate the low-probability region to avoid spurious jumps from near zero.
    f=lambda x:np.arcsinh(8*x)
    return step,logit(p),[f(k)-f(prev),f(prev),f(slow),f(peak),f(k)-f(slow)]
def run(dom,root,plan):
    rows=[r for r in plan['domains'][dom]['records'] if r['split']=='val']
    lens=[len(r['retained_original_step_ids']) for r in rows]
    ids=[r['sample_id']+':'+str(j) for r in rows for j in r['retained_original_step_ids']]
    y,c=[np.array([v for r in rows for v in r[key]],bool) for key in ['step_hallucination','prefix_hallucination']]
    h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in rows]).astype(bool)
    base=root/dom/'CurrentStepFilterWD1e2'
    frozen=rd(base/'FROZEN.json')
    def layer(i):
        leaf=base/('layer_%02d'%i)
        rec=rd(leaf/'DONE.json')
        assert rec['domain']==dom and rec['layer']==i and sha(leaf/'val.npz')==rec['val_prediction_sha256']
        with np.load(leaf/'val.npz',allow_pickle=False) as arr:
            assert np.array_equal(arr['position_id'],ids) and np.array_equal(arr['y'],y) and np.array_equal(arr['c'],c)
            q,u,_=arr['probability'].astype(float).T
        p=q+u
        original=[auc(q,y,h),auc(p,c,h)]
        for j,t in enumerate(('step','prefix')):
            assert abs(original[j][0]-rec['metrics'][t+'_AUROC']*100)<.001
        f=lambda x:np.arcsinh(8*x)
        prev=np.r_[0.,p[:-1]]
        prev[np.cumsum([0]+lens[:-1])]=0
        k=np.clip((p-q)/np.maximum(1-q,1e-7),0,1)
        balanced=auc(logit(p)+f(prev)-f(k),c,h)
        shifted=auc(logit(q)+.5*f(prev),y,h)
        return {str(i)+'a':original,str(i)+'b':[original[0],balanced],str(i)+'c':[shifted,balanced]}
    pairs={}
    for i in range(1,65):pairs.update(layer(i))
    return dict(reference=str(frozen['layer'])+'a',candidates=pairs)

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
        Path(sys.argv[2]).write_text(json.dumps(result,allow_nan=False))
    else:
        out=Path('/tmp')/(domains[0]+'.json')
        out.write_text(json.dumps(result,allow_nan=False))
        print(domains[0],sha(out))
