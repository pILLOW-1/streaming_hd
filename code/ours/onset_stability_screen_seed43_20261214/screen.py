import numpy as np, hashlib, json
from pathlib import Path

def logit(v):
    v=np.clip(v,1e-6,1-1e-6)
    return np.log(v/(1-v))

def revise(q,p,groups):
    Q,L=logit(q),logit(p)
    damp,flip,signal,control=np.zeros((4,len(p)))
    for g in groups:
        prev=L[g[0]]
        ref=peak=jump=0.
        # [probability, weighted EMA, weighted pre-onset mean] for each onset rule
        tracks=[[0.,0.,0.],[0.,0.,0.]]
        for t,i in enumerate(g):
            change=L[i]-prev
            damp[i]=-.2*peak*(1-q[i])*max(-2,min(2,change))
            flip[i]=damp[i] if change*jump<0 else 0.
            for track,h,out in zip(tracks,(q[i],.1),(signal,control)):
                mass,ema,before=track
                ema=.75*ema+.25*mass*Q[i]
                out[i]=.2*(1-q[i])*max(-2,min(2,ema-before))
                if t:
                    track[:]=[(1-h)*mass+h,(1-h)*ema+h*Q[i],(1-h)*before+h*ref]
            ref+=(Q[i]-ref)/(t+1)
            peak=max(peak,p[i])
            prev,jump=L[i],change
    yield 'WD',p
    for name,delta in [('Damp',damp),('Contrast',signal),('Combined',damp+signal),
                       ('Constant',damp+control),('Adaptive',flip+signal),('Reverse',damp-signal)]:
        yield name,np.maximum(q,1/(1+np.exp(-L-delta)))

def analyze(path,d,pin):
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha==pin['val_prediction_sha256']
    with np.load(path,allow_pickle=False) as z:
        ids=z['position_id'].astype(str).tolist()
        y,c=[z[k].astype(bool) for k in ['y','c']]
        q=z['probability'][:,0].astype(float)
        p=z['probability'][:,:2].sum(1).astype(float)
    names,steps=zip(*(s.rsplit(':',1) for s in ids))
    groups=np.split(np.arange(len(p)),np.flatnonzero(np.array(names[1:])!=np.array(names[:-1]))+1)
    assert len(set(ids))==len(p)==len(c)==len(y) and np.all(~y|c)
    steps=np.array(steps,int)
    assert len(set(names))==len(groups) and all(np.all(np.diff(steps[g])>0) for g in groups)
    prior=np.concatenate([np.maximum.accumulate(np.r_[False,c[g][:-1]]) for g in groups])
    def auc(x,pos,neg):
        b=np.sort(x[neg]);a=x[pos]
        return float(50*(b.searchsorted(a,'left')+b.searchsorted(a,'right')).mean()/len(b))
    def score(x,v):
        return [auc(x,v,b) for b in [~v,~v&~prior,~v&prior]]
    table={}
    for k,v in revise(q,p,groups):
        assert np.all(np.isfinite(v)) and np.all(v>=q-1e-6)
        table[k]=score(v,c)+[auc(v,c&~y,~c&prior),auc(v,y,~c&prior)]
    step=score(q,y)
    for val,label in [(step[0],'step'),(table['WD'][0],'prefix')]:
        assert abs(val-100*pin['metrics'][label+'_AUROC'])<.003
    for row in table.values():
        assert abs(row[0]-np.average(row[1:3],weights=[sum(~c&~prior),sum(~c&prior)]))<1e-7
        assert abs(row[2]-np.average(row[3:],weights=[sum(c&~y),sum(y)]))<1e-7
    return dict(sha=sha,n=len(p),groups=len(groups),domain=d,step=step,prefix=table)

