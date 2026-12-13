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
def jackknife(s,t,m,g):
 # Remove every positive and negative of the omitted trajectory. Add back double-subtracted pairs.
 a=t;b=(~t)&m
 pos=np.sort(s[a]);neg=np.sort(s[b])
 winp=.5*(neg.searchsorted(s[a],'left')+neg.searchsorted(s[a],'right'))
 winn=len(pos)-.5*(pos.searchsorted(s[b],'left')+pos.searchsorted(s[b],'right'))
 assert winp.sum()==winn.sum()
 n=g[-1]+1
 tot=winp.sum()
 removed=np.bincount(g[a],winp,minlength=n)+np.bincount(g[b],winn,minlength=n)
 same=np.array([pair(s[a&(g==i)],s[b&(g==i)])[0] for i in range(n)])
 den=(len(pos)-np.bincount(g[a],minlength=n))*(len(neg)-np.bincount(g[b],minlength=n))
 return 100*tot/len(pos)/len(neg),100*(tot-removed+same)/den
def run(d):
 s=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
 assert sha(s)==cfg['split_sha256']
 rows=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='val']
 ids=[r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]
 f=base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 assert sha(f)==cfg['pins'][d]['val_prediction_sha256']
 with np.load(f) as z:
  assert np.array_equal(z['position_id'],ids)
  y,c=z['y'].astype(bool),z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  vh=z['rho'].reshape(-1)
 n=[len(r['retained_original_step_ids']) for r in rows]
 g=np.repeat(np.arange(len(n)),n)
 idx=np.split(np.arange(len(q)),np.cumsum(n)[:-1])
 hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 def cond(u,v):return np.divide(v-u,1-u,out=np.zeros_like(u),where=u<1).clip(0,1)
 rr=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='train']
 tr={v['sample_id']:v for v in rr}
 with np.load(base/cfg['cross']/d/'TRAIN_OOF.npz') as f:
  tq,tp,th=f['pred'].T
  order=list(dict.fromkeys(i.rsplit(':',1)[0] for i in f['position_id']))
  assert np.array_equal(f['position_id'],[v+':'+str(k) for v in order for k in tr[v]['retained_original_step_ids']])
 ty,tc=[np.array([v for a in order for v in tr[a][j+'_hallucination']],bool) for j in ['step','prefix']]
 lengths=[len(tr[a]['retained_original_step_ids']) for a in order]
 train_idx=np.split(np.arange(len(ty)),np.cumsum(lengths)[:-1])
 def sig(v):return 1/(1+np.exp(-np.clip(v,-40,40)))
 def logit(v):
  u=v.clip(1e-6,1-1e-6);return np.log(u/(1-u))
 def design(a,b,h,I):
  a,b,h=[z.astype(float) for z in (a,b,h)]
  k=cond(a,b)
  def lag(v):return np.concatenate([np.r_[0.,v[i][:-1]] for i in I])
  A,B,H=[np.arcsinh(12*z) for z in (a,b,h)]
  last=lag(B)
  mass=np.concatenate([1-np.cumprod(1-np.r_[0,a[i][:-1]]) for i in I])
  recent=lag(A)
  K=np.arcsinh(12*k)
  cols=[A,B,H,K,last,recent,logit(a),logit(b),logit(h),mass,
        A-recent,B-last,H-lag(H),K-last,np.minimum(K,last),np.minimum(A,recent),
        np.maximum(0,K-last),np.maximum(0,H-lag(H)),np.maximum(0,A-recent)]
  for x in [A,K,H]:
   for z in [last,recent,mass,H,K]:cols.append(x*z)
  return np.column_stack(cols)
 assert len(order)==len(tr) and set(order)==set(tr)
 X=design(tq,tp,th,train_idx);V=design(q,p,vh,idx)
 mu=X.mean(0);sd=X.std(0).clip(.05)
 X=((X-mu)/sd).clip(-4,4);V=((V-mu)/sd).clip(-4,4)
 def fit(y0,s,seed,reg):
  rng=np.random.default_rng(seed)
  i,j=[rng.choice(np.flatnonzero(mask),32768) for mask in (y0,~y0)]
  Z=X[i]-X[j]
  off=logit(s.astype(float))[i]-logit(s.astype(float))[j]
  coef=np.zeros(Z.shape[1])
  for _ in range(10):
   w=sig(-off-Z@coef)
   grad=Z.T@w-reg*coef
   H=Z.T@((w*(1-w))[:,None]*Z)+reg*np.eye(len(coef))
   delta=np.linalg.solve(H,grad)
   coef+=delta
   if np.linalg.norm(delta)<1e-6:break
  return np.clip(V@coef,-2.,2.)
 trials={}
 for name,reg in [('Strong',1000),('Medium',200),('Light',40)]:
  dq=fit(ty,tq,4317,reg);dp=fit(tc,tp,4318,reg)
  for rate in [.5,1.]:
   sq=logit(q.astype(float))+rate*dq;sp=logit(p.astype(float))+rate*dp
   # Isotonic reconciliation in log odds at each position.
   mid=(sq+sp)*.5
   u=sig(np.minimum(sq,mid));b=sig(np.maximum(sp,mid))
   trials[name+('Half' if rate==.5 else 'Full')]=(u,b)
 ref=metrics(q,p,y,c,idx)
 result=dict(count=len(y),sha=sha(base/cfg["base"]/d/"CurrentStepFilterWD1e2"/("layer_%02d"%cfg["layers"][d])/"val.npz"),domain=d,control=ref,val={},uncertainty={},test=False)
 masks=[np.ones_like(hist),~hist,hist]
 refjack=[jackknife(p,c,z,g) for z in masks]
 for key,(u,v) in trials.items():
   assert np.isfinite(u+v).all() and (u<=v).all()
   met=metrics(u,v,y,c,idx)
   result['val'][key]=met
   ci=[]
   for j,z in enumerate(masks):
    m0,j0=refjack[j];m1,j1=jackknife(v,c,z,g)
    assert abs(m1-met[j+3])<1e-7
    diff=j1-j0
    se=np.sqrt(len(n)-1)*np.std(diff)
    ci.append([m1-m0-1.96*se,m1-m0+1.96*se,float(diff.min()),float(diff.max())])
   result['uncertainty'][key]=ci
 write(root/(d+'.json'),result)
 print('done',d)
run(sys.argv[1])
