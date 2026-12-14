import hashlib,json
from pathlib import Path
import numpy as np

def auc(a,b):
    b=np.sort(b)
    return float((b.searchsorted(a)+b.searchsorted(a,'right')).mean()/(2*len(b)))

def analyze(path,d,pin):
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha==pin['val_prediction_sha256']
    with np.load(path,allow_pickle=False) as z:
        ids=z['position_id'].astype(str).tolist()
        y,c=z['y'],z['c']
        assert np.isin(y,[0,1]).all() and np.isin(c,[0,1]).all() and (y<=c).all()
        y,c=y.astype(bool),c.astype(bool)
        prob=z['probability']
        assert np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1)
        p=prob[:,:2].sum(1).astype(float)
        q=prob[:,0]
    n=len(ids)
    assert len(set(ids))==len(p)==len(y)==len(c)==n
    names,steps=zip(*(k.rsplit(':',1) for k in ids))
    cuts=np.r_[0,np.flatnonzero(np.array(names[1:])!=np.array(names[:-1]))+1,n]
    assert len(set(names))==len(cuts)-1
    steps=np.array(steps,int)
    post=np.zeros(n,bool)
    peak=p.copy()
    first=p.copy()
    mean=p.copy()
    strongest=p.copy()
    boundary=p.copy()
    lost=np.zeros(n,bool)
    spans=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        assert (np.diff(steps[a:b])>0).all()
        pos=np.flatnonzero(c[a:b])
        if not len(pos):continue
        start=a+pos[0]
        post[start:b]=True
        ends=np.r_[start,np.flatnonzero(c[start+1:b]!=c[start:b-1])+start+1,b]
        for l,h in zip(ends[:-1],ends[1:]):
            spans.append((l,h))
            x=p[l:h]
            peak[l:h]=(np.maximum if c[l] else np.minimum).accumulate(x)
            boundary[l:h]=x[0]
            mean[l:h]=np.cumsum(x)/np.arange(1,len(x)+1)
            conf=np.abs(x-.5)
            best=np.maximum.accumulate(np.where(conf==np.maximum.accumulate(conf),np.arange(len(x)),0))
            strongest[l:h]=x[best]
            hit=(x>=.5)==c[l]
            if hit.any():
                fail=~hit & np.maximum.accumulate(hit)
                lost[l:h]=fail
                first[l:h][fail]=x[hit.argmax()]
    pre=~post
    neg=post&~c
    assert not c[pre].any() and np.array_equal(lost,((p>=.5)!=c)&((peak>=.5)==c))
    def stats(s):
        vals=[auc(s[c],s[mask]) for mask in [~c,pre,neg]]
        assert abs(vals[0]-(pre.sum()*vals[1]+neg.sum()*vals[2])/(~c).sum())<1e-10
        return vals
    raw=stats(p)
    assert abs(raw[0]-pin['metrics']['prefix_AUROC'])<1e-6 and abs(auc(q[y],q[~y])-pin['metrics']['step_AUROC'])<1e-6
    out=dict(mean=stats(mean),strongest=stats(strongest),raw=raw,keep=stats(peak),repair=stats(first),boundary=stats(boundary),keep_U=stats(np.where(c,peak,p)),keep_R=stats(np.where(neg,peak,p)))
    rng=np.random.default_rng(43)
    noise=rng.random(n)
    bias=noise.copy()
    for l,h in spans:bias[l:h]=(np.maximum if c[l] else np.minimum).accumulate(noise[l:h])
    out.update(noise=stats(noise),noise_keep=stats(bias))
    counts={}
    for k,mask in [('U',c),('R',neg),('post',post)]:
        counts[k]=[int(mask.sum()),int((mask&((p>=.5)!=c)).sum()),int((mask&lost).sum())]
    return dict(domain=d,sha=sha,n=n,trajectories=len(cuts)-1,segments=len(spans),scores=out,counts=counts,
                alignment=hashlib.sha256(('\n'.join(ids)).encode()+y.tobytes()+c.tobytes()).hexdigest())
