from pathlib import Path
import time,os,json,hashlib,sys
import numpy as np
root=Path.cwd()
cfg=json.loads((root/'config.json').read_bytes())
base=root.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(o,allow_nan=False));t.replace(p)
def pair(x,y):
 y=np.sort(y)
 return np.array([.5*(y.searchsorted(x,'left')+y.searchsorted(x,'right')).sum(),len(x)*len(y)])
def metrics(q,p,y,c,idx):
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 u=c&~y&h;r=~c&h
 total=pair(p[u],p[r]);same=sum(pair(p[i][u[i]],p[i][r[i]]) for i in idx)
 def auc(v):return 100*v[0]/v[1]
 def measure(s,t):return [auc(pair(s[t],s[~t&j])) for j in [np.ones(len(y),bool),~h,h]]
 return measure(q,y)+measure(p,c)+[auc(total-same)]
def expit(x):return 1/(1+np.exp(-x))
def logit(x):
 a=x.clip(1e-6,1-1e-6)
 return np.log(a/(1-a))
def breakdown(q,p,y,c,I):
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 r=h&~c
 def stats(x):
  w,n=map(float,x)
  return dict(pairs=int(n),loss=n-w,auc=100*w/n if n else None)
 out={}
 for name,mask in [('New',y),('Carry',c&~y&h),('FirstCarry',c&~y&~h)]:
  total=pair(p[mask],p[r]);same=sum(pair(p[i][mask[i]],p[i][r[i]]) for i in I)
  out[name]=[stats(total),stats(same),stats(total-same)]
 assert sum(v[0]['pairs'] for v in out.values())==c.sum()*r.sum()
 return out
def design(q,p,rho,I):
 k=np.clip((p-q)/np.maximum(1-q,1e-9),0,1)
 lag=lambda x:np.concatenate([np.r_[0.,x[i][:-1]]for i in I])
 h=np.empty_like(p)
 for i in I:
  z=0.
  for t in i:
   g=.15+.85*abs(k[t]-z)
   h[t]=z+g*(k[t]-z)
   z=q[t]+(1-q[t])*h[t]
 v=lag(p)
 odds=np.exp(2*(k-h));b=q+(1-q)*h*odds/(1-h+h*odds)
 f=lag(q/np.maximum(p,1e-8))
 X=[q,p,k,rho,v,f,v*(1-rho),k-v,k-h,lag(rho)-rho,lag(q),lag(q)*rho]
 for g in [.08,.3]:
  for a in (f,v,lag(q),lag(rho)):
   o=np.empty_like(q)
   for i in I:
    z=0.
    for t in i:
     z+=g*(a[t]-z);o[t]=z
   X.extend([o,a-o])
 return np.column_stack(X),b
def train(d):
 s=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
 assert sha(s)==cfg['split_sha256']
 rows={v['sample_id']:v for v in json.loads(s.read_bytes())['domains'][d]['records'] if v['split']=='train'}
 folder=base/cfg['cross']/d
 with np.load(folder/'TRAIN_OOF.npz') as f:
  q,p,r=f['pred'].T.astype(float)
  order=list(dict.fromkeys(i.rsplit(':',1)[0] for i in f['position_id']))
  assert np.array_equal(f['position_id'],[v+':'+str(k) for v in order for k in rows[v]['retained_original_step_ids']])
 y,c=[np.array([v for a in order for v in rows[a][j+'_hallucination']],bool) for j in ['step','prefix']]
 I=np.split(np.arange(len(q)),np.cumsum([len(rows[a]['retained_original_step_ids'])for a in order])[:-1])
 g=np.repeat(np.arange(len(I)),[len(i) for i in I])
 assert len(set(rows[a]['question_family_id'] for a in order))==len(I)

 cover=np.zeros(len(q),int)
 for k in range(5):
  with np.load(folder/f'fold{k}.npz') as f:
   j=f['idx'];np.add.at(cover,j,1);assert np.allclose(f['pred'],np.stack([q,p,r],1)[j])
 assert np.all(cover==1) and len(set(rows[a]['question_family_id'] for a in order))==len(I)
 x,b=design(q,p,r,I)
 center=x.mean(0);scale=x.std(0).clip(.01);x=(x-center)/scale
 prev=np.concatenate([np.r_[False,c[i][:-1]]for i in I])
 hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]])for i in I])
 persist=c&~y&prev;rec=~c&hist
 def fit(u,v,s):
  a=x[u];b=x[v];delta=a.mean(0)-b.mean(0)
  cov=.5*(np.cov(a.T)+np.cov(b.T))
  l=logit(s)
  rhs=delta-.5*(np.mean((a-a.mean(0))*l[u,None],0)+np.mean((b-b.mean(0))*l[v,None],0))
  return np.linalg.solve(cov+.5*np.eye(len(delta)),rhs)
 weights=[fit(persist,m,b)for m in [rec&~prev,rec&prev,rec]]+[fit(c,~c,b),fit(y,~y,q)]
 np.savez(root/(d+'_private_fit.npz'),center=center,scale=scale,weights=weights)
 return center,scale,weights
def predict(q,p,rho,I,center,scale,weights):
 x,b=design(q,p,rho,I)
 shift=(x-center)/scale
 adj=[shift@w for w in weights]
 for name,z in zip(cfg['variants'],[0,adj[0],adj[1],adj[2],.35*adj[2],adj[2],0,adj[3]]):
  u=q if name not in ['Joint','StepOnly'] else expit(logit(q)+adj[4])
  y=expit(logit(b)+z)
  yield name,u,np.maximum(y,u)
def audit(p,y,c,I):
 # Positive group: history present, no new Step error. Negative group: recovered.
 prev=np.concatenate([np.r_[False,c[i][:-1]] for i in I])
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in I])
 u=h&~y&c;r=h&~c
 out={}
 for i,a in [('persist',u&prev),('return',u&~prev)]:
  for j,b in [('repair',r&prev),('recovered',r&~prev)]:
   win,n=pair(p[a],p[b]);out[i+'_'+j]=[float(win),int(n)]
 return out
def run(d):
 params=train(d)
 local=d in ('Math','Multi-hop')
 f=Path(sys.argv[2]) if local else base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 pin=cfg['pins'][d]
 assert sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  ids=z['position_id'].astype(str).tolist()
  y,c=z['y'].astype(bool),z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  rho=z['rho'].reshape(-1).astype(float)
 assert len(set(ids))==len(ids)==len(rho) and np.all(~y|c)
 names=[a.rsplit(':',1)[0] for a in ids];steps=np.array([int(a.rsplit(':',1)[1]) for a in ids])
 idx=np.split(np.arange(len(ids)),np.flatnonzero(np.array(names[:-1])!=np.array(names[1:]))+1)
 assert len(set(names))==len(idx) and all(np.all(np.diff(steps[i])>0) for i in idx)
 ref=metrics(q,p,y,c,idx)
 assert max(abs(ref[i]-100*pin['metrics'][k+'_AUROC']) for i,k in [(0,'step'),(3,'prefix')])<.003
 prev=np.concatenate([np.r_[False,c[i][:-1]] for i in idx]);m=prev&~c
 def boundary(v):
  x,n=pair(v[c],v[m]);return float(100*x/n)
 output=dict(pairs={'WD':audit(p,y,c,idx)},domain=d,control=ref,val={},count=len(ids),groups=len(idx),sha=sha(f),test=False)
 for name,u,v in predict(q.astype(float),p.astype(float),rho,idx,*params):
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['pairs'][name]=audit(v,y,c,idx)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(Path(sys.argv[3]) if local else root/(d+'.json'),output)
run(sys.argv[1])