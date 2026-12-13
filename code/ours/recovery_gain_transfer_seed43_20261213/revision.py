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
def logit(v):
 a=v.clip(1e-5,1-1e-5);return np.log(a/(1-a))
def sig(x):return 1/(1+np.exp(-x.clip(-35,35)))
def design(q,p,r,I):
 Q=logit(q);P=logit(p);R=logit(r)
 def past(v,a):
  b=np.empty_like(v)
  for i in I:
   z=v[i[0]]
   for j in i:b[j]=z;z+=a*(v[j]-z)
  return b
 prev=past(p,1);peak=np.concatenate([np.maximum.accumulate(np.r_[0,p[i][:-1]])for i in I])
 change=(R-past(R,.15)).clip(-3,3)
 x=np.column_stack([np.ones(len(q)),Q,P,R,prev,peak,change,p-prev,q-past(q,1)])
 for v in [Q,P]:
  for a in [.15,.65]:
   delta=(past(v,a)-v).clip(-3,3)
   x=np.column_stack([x,delta,delta*change,delta*peak,delta*prev,np.maximum(delta,0),np.minimum(delta,0)*r])
 return x.clip(-8,8)
def fit(x,z,t,i,j,reg):
 a=x[i];b=x[j];m=a.mean(0);m[0]=0;s=a.std(0).clip(.1)
 s[0]=1;a=(a-m)/s;b=(b-m)/s
 w=np.zeros(a.shape[1])
 for _ in range(6):
  v=sig(z[i]+a@w)
  w-=np.linalg.solve((a.T*(v*(1-v)))@a/len(i)+reg*np.eye(len(w)),a.T@(v-t[i])/len(i)+reg*w)
 return (b@w).clip(-1.5,1.5)
def run(d):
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
 x=design(q,p,r,I);n=len(q)
 pin=cfg['pins'][d]
 f=base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%pin['layer'])/'val.npz'
 assert sha(f)==pin['val_prediction_sha256']
 vr=[a for a in json.loads(s.read_bytes())['domains'][d]['records'] if a['split']=='val']
 assert {a['question_family_id'] for a in vr}.isdisjoint({a['question_family_id']for a in rows.values()})
 with np.load(f) as z:
  assert np.array_equal(z['position_id'],[a['sample_id']+':'+str(j)for a in vr for j in a['retained_original_step_ids']])
  Q=z['probability'][:,0].astype(float);P=z['probability'][:,:2].sum(1).astype(float);R=z['rho'].reshape(-1).astype(float)
  Y=z['y'].astype(bool);C=z['c'].astype(bool)
 J=np.split(np.arange(len(Q)),np.cumsum([len(a['retained_original_step_ids']) for a in vr])[:-1])
 X=np.vstack([x,design(Q,P,R,J)])
 def change(v,t,reg):return fit(X,logit(v),t,np.arange(n),np.arange(n,len(X)),reg)
 result=dict(domain=d,control=metrics(Q,P,Y,C,J),val={},test=False,sha=sha(f))
 reg=.1 if d=='Logic' else .01
 U=sig(logit(Q)+change(q,y,reg))
 if d=='Logic':
  V=np.maximum(U,sig(logit(P)+change(p,c,reg)))
  result['val']['Both10']=metrics(U,V,Y,C,J)
 else:
  result['val']['Step01']=metrics(np.minimum(U,P),P,Y,C,J)
  def avg(v):
   out=np.zeros_like(v)
   for i in J:
    a=v[i[0]]
    for j in i:out[j]=a;a=.85*a+.15*v[j]
   return out
  l=logit(P);b=avg(l);r0=logit(R)
  smooth=.3*(b-l).clip(-2,2)
  safe=np.where(smooth>0,smooth*np.exp(-(r0-avg(r0)).clip(0,3)),smooth*np.exp(-(l-b).clip(0,2)))
  V=np.maximum(Q,sig(l+safe))
  result['val']['GuardStep01']=metrics(np.minimum(U,V),V,Y,C,J)
 write(root/(d+'.json'),result)
run(sys.argv[1])