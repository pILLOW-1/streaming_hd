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
def lag(v,I):return np.concatenate([np.r_[0.,v[i][:-1]]for i in I])
def inputs(q,p,r,I):
 q,p,r=[z.astype(float) for z in (q,p,r)]
 k=np.clip((p-q)/np.maximum(1-q,1e-10),0,1)
 prev=lag(p,I);last=lag(q,I)
 peak=np.concatenate([np.maximum.accumulate(prev[i])for i in I])
 A,B,H,K,L,Q,M=[np.arcsinh(8*v) for v in (q,p,r,k,prev,last,peak)]
 diff=K-L
 X=np.column_stack([A,B,H,K,L,Q,M,diff,abs(diff),A-Q,H-lag(H,I),K*L,A*L,H*L,A*Q,Q*L,abs(A-Q),abs(H-lag(H,I)),M-L])
 return X,k,prev
def recur(q,k,g,I):
 out=np.empty_like(q)
 for i in I:
  z=0.
  for j in i:
   z=q[j]+(1-q[j])*((1-g[j])*z+g[j]*k[j])
   out[j]=z
 return out
def adjust(q,x):
 a=np.exp(x.clip(-2.,2.));return q*a/(1-q+q*a)
def mass(q,I):
 return np.concatenate([1-np.cumprod(1-np.r_[0.,q[i][:-1]]) for i in I])
def fixed(q,p,r,I):
 _,k,prev=inputs(q,p,r,I)
 h=mass(q,I);s=np.clip(k/np.maximum(h,1e-8),0,1)
 delta=np.abs(s-np.clip(prev/np.maximum(h,1e-8),0,1))
 hnew=q+(1-q)*h
 out={}
 for name,g in [('Half',np.full(len(q),.5)),('Relative',delta),('Inertia',.25+.5*delta)]:
  v=recur(q,h*s,g,I)
  assert np.all(v<=hnew+1e-7)
  out[name]=(q,v)
 return out
def learned(q,p,r,I,tq,tp,tr,J,ty,tc):
 X,tk,tprev=inputs(tq,tp,tr,J);V,k,prev=inputs(q,p,r,I)
 mu=X.mean(0);sd=X.std(0).clip(.03)
 X=((X-mu)/sd).clip(-5,5);V=((V-mu)/sd).clip(-5,5)
 def solve(Z,z,t,reg):
  coef=np.zeros(Z.shape[1])
  for _ in range(18):
   w=expit(np.clip(z+Z@coef,-30,30))
   grad=Z.T@(t-w)-reg*coef
   H=Z.T@((w*(1-w))[:,None]*Z)+reg*np.eye(len(coef))
   dx=np.linalg.solve(H,grad);coef+=dx
   if np.linalg.norm(dx)<1e-7:break
  return coef
 # Match the positive and negative history flags in the TRAIN objective only.
 history=np.concatenate([np.maximum.accumulate(np.r_[False,tc[i][:-1]])for i in J])
 rng=np.random.default_rng(4317)
 a,b=[np.concatenate([rng.choice(np.flatnonzero((ty==label)&(history==h)),16384)for h in [False,True]]) for label in [True,False]]
 ix=[4,5,6,11,12,13,14,15,18]
 Z=X[:,ix];score=logit(tq.astype(float))
 w=solve(Z[b]-Z[a],score[a]-score[b],np.ones(len(a)),300.)
 u=adjust(q,-.5*(V[:,ix]@w))
 mask=history&~ty
 flip=(tc!=lag(tc,J))[mask]
 def bias(v):return np.column_stack([np.ones(len(v)),v])
 T=bias(X[mask]);W=bias(V)
 gcoef=solve(T,0.,flip.astype(float),np.r_[.001,np.full(X.shape[1],20.)])
 gate=expit(W@gcoef)
 zcoef=solve(T,0.,tc[mask].astype(float),np.r_[.001,np.full(X.shape[1],20.)])
 fresh=expit(W@zcoef)
 # Fresh predicts conditional unresolved status on previously positive histories.
 h=mass(q,I);hm=q+(1-q)*h
 prior=mass(tq.astype(float),J)
 mean=np.full_like(q,expit(T@gcoef).mean())
 cap=np.minimum(1.,np.maximum(0.,k/np.maximum(h,1e-8)))
 equal=float(prior[~ty].mean())
 arms={}
 for name,z,g in [('Open',fresh,gate),('Mean',equal*fresh,gate),('Bound',h*fresh,gate),('BoundConstant',h*fresh,mean),('BoundFast',h*fresh,np.ones_like(q)),('Blend',.5*h*(fresh+cap),gate),('JointBound',h*fresh,gate)]:
  b=recur(q,z,g,I)
  if name not in ['Open','Mean']: assert np.all(b<=hm+1e-7)
  if name=='JointBound':
   # Keep the matched Step readout separate. Preserve the bounded state for the next transition.
   arms[name]=(u,np.maximum(b,u))
  else:arms[name]=(q,b)
 # Estimate first-error hazard from clean histories only. Include first carry due to retained gaps.
 clean=~history
 A=bias(X[clean])
 coef=solve(A,logit(tq[clean].astype(float)),tc[clean].astype(float),np.r_[.001,np.full(X.shape[1],30.)])
 hz=adjust(q,W@coef)
 calibrated=mass(hz,I)
 # Change the prior of the proposal alone. Its support may be smaller than WD's.
 arms['Hazard']=(q,recur(q,calibrated*fresh,gate,I))
 arms['Conservative']=(q,recur(q,np.minimum(h,calibrated)*fresh,gate,I))
 return arms,dict(coef_hazard=coef.tolist(),coef_proposal=zcoef.tolist(),coef_step=w.tolist(),coef_gate=gcoef.tolist(),mu=mu.tolist(),sd=sd.tolist()),[h,calibrated]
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
 q=q.astype(float);p=p.astype(float)
 trials=fixed(q,p,rho,idx)
 if not local:
  s=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
  assert sha(s)==cfg['split_sha256']
  rows=[row for row in json.loads(s.read_bytes())['domains'][d]['records'] if row['split']=='val']
  assert ids==[row['sample_id']+':'+str(i) for row in rows for i in row['retained_original_step_ids']]
  assert all(np.array_equal(t,[x for row in rows for x in row[j+'_hallucination']]) for t,j in [(y,'step'),(c,'prefix')])
  rr=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='train']
  tr={v['sample_id']:v for v in rr}
  with np.load(base/cfg['cross']/d/'TRAIN_OOF.npz') as ofile:
   tq,tp,th=ofile['pred'].T
   order=list(dict.fromkeys(i.rsplit(':',1)[0] for i in ofile['position_id']))
   assert np.array_equal(ofile['position_id'],[v+':'+str(k) for v in order for k in tr[v]['retained_original_step_ids']])
  ty,tc=[np.array([v for a in order for v in tr[a][j+'_hallucination']],bool) for j in ['step','prefix']]
  lengths=[len(tr[a]['retained_original_step_ids']) for a in order]
  train_idx=np.split(np.arange(len(ty)),np.cumsum(lengths)[:-1])
  assert len(order)==len(tr) and set(order)==set(tr)
  arms,info,gate=learned(q,p,rho,idx,tq,tp,th,train_idx,ty,tc)
  trials.update(arms)
  history=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]])for i in idx])
  output['history_audit']=[]
  for score in gate:
   w,n=pair(score[history],score[~history])
   output['history_audit'].append([100*w/n,float(score[~history].mean()),float(score[history].mean())])
  output['oof_sha']=sha(base/cfg['cross']/d/'TRAIN_OOF.npz')
  write(root/(d+'.private.json'),info)
 for name,(u,v) in trials.items():
  assert np.all(np.isfinite(v)) and (u<=v+1e-7).all()
  output['pairs'][name]=audit(v,y,c,idx)
  output['val'][name]=metrics(u,v,y,c,idx)
 write(Path(sys.argv[3]) if local else root/(d+'.json'),output)
run(sys.argv[1])