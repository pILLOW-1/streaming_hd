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
    s=rho+eta
    assert np.all((rho>=0)&(rho<=1))
    coef=1-s
    window=ok&h&~y
    amp=abs((1-q)*coef)*ok
    a=dict(coverage=float(ok.mean()),negative=float((coef[window]<0).mean()),lag={})
    for lag in [1,2,4,8]:
        keep=window & (np.arange(len(q))-np.repeat(start,lens)>=lag)
        for i in range(1,lag):keep &= np.roll(ok,i)
        v=np.prod([np.roll(amp,i)[keep] for i in range(lag)],axis=0)
        a['lag'][str(lag)]=[len(v),*np.percentile(v,[50,90]).tolist()]
    def influence(x,neg):
        pos=x[c];other=x[neg]
        def win(z,v):
            z=np.sort(z)
            return (z.searchsorted(v,'left')+z.searchsorted(v,'right'))/(2*len(z))
        u=win(other,pos);v=1-win(pos,other)
        assert abs(u.mean()-v.mean())<1e-9
        z=np.zeros_like(x)
        z[c]=(u-u.mean())/len(u)
        z[neg]=(v-v.mean())/len(v)
        return np.add.reduceat(z,start)
    a['trajectories']=len(lens)
    states={}
    for name,b in [('reference',coef),('clip',coef.clip(0)),('reflect',abs(coef)),('equilibrium',np.zeros_like(coef))]:
        ratio=np.divide(1-b,s,out=np.ones_like(s),where=s>1e-12)
        rr=rho*ratio;ee=eta*ratio
        assert max(abs(rr*eta-ee*rho))<1e-10 and max(rr.max(),ee.max())<=1+1e-10
        new=p.copy()
        for i in np.flatnonzero(ok):
            new[i]=q[i]+(1-q[i])*(new[i-1]*(1-rr[i])+(1-prior[i]-new[i-1])*ee[i])
        assert np.isfinite(new).all() and (new>=q-2.e-6).all() and (new<=1-clean+2.e-6).all()
        if name=='reference':
            a['max_error']=float(abs(new-p).max())
            assert a['max_error']<1.e-5
            new=p
        states[name]=auc(new,c,h)
        ci=[]
        for i,neg in [(0,~c),(2,~c&h)]:
            inf=influence(new,neg)-influence(p,neg)
            half=196*np.linalg.norm(inf)*np.sqrt(len(lens)/(len(lens)-1))
            delta=states[name][i]-states['reference'][i]
            ci.append([float(delta-half),float(delta+half)])
        a[name]=ci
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
