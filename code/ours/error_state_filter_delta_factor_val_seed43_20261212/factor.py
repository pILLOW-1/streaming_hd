import sys, json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

root=Path('/workspace/qwen_relation/results')
previous='error_state_filter_current_step_wd1e2_seed43_20261209'
source='error_state_filter_delta_joint64_seed43_20261212'
target=root/'error_state_filter_delta_factor_val_seed43_20261212'
plan=Path('/workspace/streaming_hd/ours')/source/'SPLIT.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def auc(x,y,h):
    a=np.sort(x[y])
    v=x[~y]
    rank=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    post=h[~y]
    return np.array([rank.mean(),rank[~post].mean(),rank[post].mean()])*100
def run(d):
    assert sha(plan)=='fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124'
    rows=[r for r in read(plan)['domains'][d]['records'] if r['split']=='val']
    keys=[r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]
    lens=[len(r['retained_original_step_ids']) for r in rows]
    y,c=[np.array([v for r in rows for v in r[k]],bool) for k in ('step_hallucination','prefix_hallucination')]
    h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in rows]).astype(bool)
    def load(i):
        if i:
            base=root/source/d/'JointDeltaWD1e2'
        else:
            base=root/previous/d/'CurrentStepFilterWD1e2'
            i=read(base/'FROZEN.json')['layer']
        leaf=base/f'layer_{i:02d}'
        rec=read(leaf/'DONE.json')
        assert rec['layer']==i and rec['domain']==d and sha(leaf/'val.npz')==rec['val_prediction_sha256']
        with np.load(leaf/'val.npz',allow_pickle=False) as a:
            assert np.array_equal(a['position_id'],keys) and np.array_equal(a['c'],c) and np.array_equal(a['y'],y)
            q,u,_=a['probability'].astype(float).T
        return np.stack([q,u]),rec['val_prediction_sha256']
    with ThreadPoolExecutor(max_workers=6) as pool:pairs=list(pool.map(load,range(65)))
    q,u=np.stack([a for a,_ in pairs],1)
    p=q+u
    Y=np.stack([auc(v,y,h) for v in q])
    C=np.stack([auc(v,c,h) for v in p])
    # Accumulate the probability of at least one previous error within retained history.
    H=np.zeros_like(q)
    off=0
    for n in lens:
        H[:,off+1:off+n]=1-np.cumprod(1-q[:,off:off+n-1],1)
        off+=n
    den=(1-q)*H
    S=np.divide(u,den,out=np.zeros_like(u),where=den>1e-7).clip(0,1)
    assert np.max(abs(q+(1-q)*H*S-p))<2e-5
    def top(v,k=5):return (np.argsort(-v[1:],kind='stable')[:k]+1).tolist()
    qi=top(Y[:,0]); pi=top(C[:,0]); si=top(C[:,2])
    z=dict(domain=d,base=[Y[0].tolist(),C[0].tolist()],step=qi,prefix=pi,post=si,grid=[],hashes=[a[1] for a in pairs])
    for count in (1,5):
        a=q[qi[:count]].mean(0)
        z['grid'].append([count,'direct',0,auc(a,y,h).tolist(),auc(p[pi[:count]].mean(0),c,h).tolist()])
        for name,idx in [('joint',pi),('post',si),('step',qi)]:
            f=S[idx[:count]].mean(0)
            for bias in (.5,1,2):
                mass=1-(1-H[qi[:count]].mean(0))**bias
                b=a+(1-a)*mass*f
                z['grid'].append([count,name,bias,auc(a,y,h).tolist(),auc(b,c,h).tolist()])
    z['best_single']=[float(Y[qi[0],0]),float(C[pi[0],0])]
    z['best_factored']=max(z['grid'],key=lambda a:a[4][0])
    target.mkdir(exist_ok=True)
    with (target/(d+'.json')).open('x') as out:json.dump(z,out)
    print(json.dumps({k:z[k] for k in ('domain','base','step','prefix','post','best_single','best_factored')}|dict(mean5=z['grid'][10])))
if __name__=='__main__':run(sys.argv[1])