import control as c,json
slot=next(i for i in c.SLOTS if not (c.STATE/f'CLOSED_{i}.json').exists())
code="""import numpy as np,json,hashlib
from pathlib import Path
r=Path(RUN)
res={}
for d in ('Logic','Factuality','Science'):
 root=r/d/'Hysteresis'
 cand=[json.loads(f.read_text()) for f in sorted(root.glob('layer_*/DONE.json'))]
 if not cand:continue
 rank=lambda x:(x['metrics']['mean_AUROC'],x['metrics']['mean_AP'],-x['metrics']['mean_BCE'])
 best=max(cand,key=rank)
 f=root/('layer_%02d'%best['layer'])/'val.npz'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==best['val_prediction_sha256']
 with np.load(f,allow_pickle=False)as z:
  ids=z['position_id'];q=z['probability'][:,0];p=z['probability'][:,:2].sum(1);lo=z['eta'].astype(float);hi=1-z['rho'].astype(float);y=z['y'];c=z['c']
 names=[k.rsplit(':',1)[0]for k in ids];start=np.r_[0,np.flatnonzero(np.array(names[1:])!=np.array(names[:-1]))+1,len(p)]
 M=np.zeros_like(q);post=np.zeros(len(q),bool)
 for a,b in zip(start,start[1:]):
  M[a+1:b]=1-np.cumprod(1-q[a:b-1]);post[a+1:b]=np.maximum.accumulate(c[a:b-1])>0
 prev=np.roll(p,1);prev[start[:-1]]=0
 h=np.clip(prev,M*lo,M*hi);err=float(abs(q+(1-q)*h-p).max())
 assert err<2e-5 and (lo<=hi+1e-6).all()
 keep=(prev>=M*lo)&(prev<=M*hi)
 u=np.roll(c,1)
 masks={'post_no_new':post&(y==0),'stay':post&(y==0)&(c==u),'switch':post&(y==0)&(c!=u)}
 res[d]=dict(sha=best['val_prediction_sha256'],layer=best['layer'],candidates=len(cand),maxerr=err,width=float((hi-lo)[post].mean()),counts={k:[int(m.sum()),int(keep[m].sum())]for k,m in masks.items()})
print(json.dumps(res))""".replace('RUN',repr(c.RUN))
v=json.loads(c.command(slot,code))
c.write(c.STATE/'VAL_PROJECTION.json',v)
print(v)
