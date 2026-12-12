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
def binary(x,y,mask):
    a=x[mask&y];b=x[mask&~y]
    a.sort()
    assert len(a) and len(b)
    v=100*(1-(a.searchsorted(b,'left')+a.searchsorted(b,'right')).mean()/(2*len(a)))
    return [float(v),int(len(a)),int(len(b))]
def probe(q,p,rho,lens,y,c,h):
    start=np.cumsum([0]+lens[:-1])
    prev=np.roll(p,1);prev[start]=0
    old=np.roll(c,1);old[start]=False
    clean=np.concatenate([np.cumprod(1-ss) for ss in np.split(q,start[1:])])
    prior=np.roll(clean,1);prior[start]=1
    w=1-prior-prev
    assert min(w)>-1.e-5 and np.isfinite(rho).all()
    den=(1-q)*w
    ok=den>=1.e-3
    num=p-q-(1-q)*prev*(1-rho)
    eta=np.zeros_like(q)
    eta[ok]=num[ok]/den[ok]
    err=np.abs(eta[ok]-np.clip(eta[ok],0,1))
    assert err.max()<.002
    eta=eta.clip(0,1)
    check=q+(1-q)*(prev*(1-rho)+w*eta)
    assert np.max(abs(check[ok]-p[ok]))<2.e-6
    U=old&~y
    R=h&~old&~y
    a=dict(recovery=binary(rho,~c,U),reentry=binary(eta,c,R&ok),R=int(R.sum()),U=int(U.sum()),
           recovered_coverage=float(ok[R].mean()),valid=int(ok.sum()),max_replay_error=float(np.max(abs(check[ok]-p[ok]))),
           inversion_pct=float(100*(rho[ok&h&~y]+eta[ok&h&~y]>1).mean()),
           recovery_delta=binary(prev-p,~c,U),reentry_delta=binary(p-prev,c,R&ok),
           current_step_on_recovery=binary(-q,~c,U),current_step_on_reentry=binary(q,c,R&ok))
    # Reintegrate the two transition heads. At ill-conditioned steps copy baseline mass.
    states={}
    for name,sr,se in [('reference',1,1),('slow',.25,.25),('repair',1,.25),('return',.25,1),('fast',2,2)]:
        rr=1-(1-rho)**sr;ee=1-(1-eta)**se
        new=p.copy()
        for i in range(len(q)):
            if not ok[i]:continue
            new[i]=q[i]+(1-q[i])*(new[i-1]*(1-rr[i])+(1-prior[i]-new[i-1])*ee[i])
        assert np.isfinite(new).all() and (new>=q-2.e-6).all() and (new<=1-clean+2.e-6).all()
        if name=='reference':
            a['max_rollout_error']=float(abs(new-p).max())
            assert a['max_rollout_error']<1.e-5
            new=p
        states[name]=auc(new,c,h)
    return a,states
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
    out['events'],out['prefix']=probe(q,p,rho,lens,y,c,h)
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
