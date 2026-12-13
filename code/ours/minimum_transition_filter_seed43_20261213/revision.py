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
 with np.load(base/cfg['prior_ridge']/d/'val.npz') as z:
  assert np.array_equal(z['position_id'],ids);ridge=z['q']
 n=[len(r['retained_original_step_ids']) for r in rows]
 g=np.repeat(np.arange(len(n)),n)
 idx=np.split(np.arange(len(q)),np.cumsum(n)[:-1])
 hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 def cond(u,v):return np.divide(v-u,1-u,out=np.zeros_like(u),where=u<1).clip(0,1)
 ks={'B':cond(q,p)}
 if d=='Science':
  with np.load(base/cfg['prior_score']/'Science.T2.val.npz') as z:
   assert np.allclose(metrics(z['q'],z['p'],y,c,idx),json.loads((base/cfg['prior_score']/'Science.json').read_bytes())['val']['2'])
   ks['B']=cond(z['q'],z['p'])
 if d=='Science':
  with np.load(base/cfg['hidden']/d/'R4_quarter.npz') as z:
   assert np.array_equal(z['position_id'],ids)
   ks['B']=cond(z['q'],z['p'])
 rr=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='train']
 tr={v['sample_id']:v for v in rr}
 with np.load(base/cfg['cross']/d/'TRAIN_OOF.npz') as f:
  tq,tp,trho=f['pred'].T
  order=list(dict.fromkeys(i.rsplit(':',1)[0] for i in f['position_id']))
  assert np.array_equal(f['position_id'],[v+':'+str(k) for v in order for k in tr[v]['retained_original_step_ids']])
 ty,tc=[np.array([v for a in order for v in tr[a][j+'_hallucination']],bool) for j in ['step','prefix']]
 lengths=[len(tr[a]['retained_original_step_ids']) for a in order]
 train_idx=np.split(np.arange(len(ty)),np.cumsum(lengths)[:-1])
 def sig(v):return 1/(1+np.exp(-np.clip(v,-40,40)))
 def logit(v):
  u=v.clip(1e-6,1-1e-6);return np.log(u/(1-u))
 def channels(a,b,rho,I):
  a,b,rho=[x.astype(float) for x in (a,b,rho)]
  ks=cond(a,b)
  out=np.zeros((len(a),14))
  for i in I:
   U=np.zeros(4);R=U.copy();ever=0.
   for j in i:
    u=U.sum();r=R.sum()
    rate=np.clip((u-ks[j])/u,0,1) if u>1e-7 else 0.
    keep=u*(1-rate)
    enter=np.clip(ks[j]-keep,0,r)
    def shift(x):return np.array([0,x[0],x[1],x[2]+x[3]])
    decay=enter/max(r,1e-12)
    z=U/max(u,1e-12);w=R/max(r,1e-12)
    out[j]=np.r_[u,r,rate,decay,z[:3],w[:3],u*z[0],r*w[0],rate*z[0],decay*w[0]]
    nu=(1-a[j])*(1-rate)*shift(U);nu[0]=a[j]+(1-a[j])*enter
    nr=(1-a[j])*(1-decay)*shift(R);nr[0]=(1-a[j])*u*rate
    ever+=a[j]*(1-ever)
    U=nu*b[j]/max(nu.sum(),1e-14)
    R=nr*max(0,ever-b[j])/max(nr.sum(),1e-14)
  return out
 with np.load(base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz') as f:
  vr=np.zeros_like(q)
 tx=channels(tq,tp,trho,train_idx);vx=channels(q,p,vr,idx)
 for i in idx[:5]:
  part=i[:6]
  np.testing.assert_allclose(channels(q,p,vr,[part])[part],vx[part])
 def fit(X,k,c,y,keep,cols):
  f=keep & (~y) & (k>0) & (k<1)
  x=X[f][:,cols];m=x.mean(0);s=x.std(0).clip(.05)
  x=((x-m)/s).clip(-4,4)
  t=c[f];z=logit(k[f]);w=np.zeros(len(cols))
  for it in range(20):
   h=sig(z+x@w)
   v=np.linalg.solve(x.T@((h*(1-h))[:,None]*x)+100*np.eye(len(w)),x.T@(t-h)-100*w)
   w+=v
   if np.linalg.norm(v)<1e-7:break
  def delta(Z):return (((Z[:,cols]-m)/s).clip(-4,4)@w).clip(-2,2)
  return delta
 tk=cond(tq,tp);vk=cond(q,p)
 def change(x,inc):return np.where((x==0)|(x==1)|(inc==0),x,sig(logit(x)+inc))
 trials={'WD':(q,vk)}
 details={}
 model=fit(tx,tk,tc,ty,np.ones(len(tc),bool),list(range(14)))
 dlt=model(vx)
 oq=logit(ridge)-logit(q)
 trials={'WD':(q,vk)}
 # Prior-step state and conditional carry are revised before incorporating Step evidence.
 peak=np.concatenate([np.maximum.accumulate(np.r_[0,p[i][:-1]]) for i in idx])
 for name,offset in [('Quarter',.25*dlt),('Half',.5*dlt),('Peak',peak*.5*dlt),('Full',dlt)]:
  k=change(vk,offset)
  target=q+(1-q)*k
  for j,w in [('Step',1.),('Even',.5),('State',0.)]:
   # KL projection, constrained to new error being a subset of unresolved.
   conflict=ridge>target
   joint=sig(w*logit(ridge)+(1-w)*logit(target))
   u=np.where(conflict,joint,ridge);v=np.where(conflict,joint,target)
   assert (u<=v+1e-8).all()
   trials[name+j]=(u,cond(u,v))
  # Decompose Step revision into changes to the conditional new-error share only.
  frac=np.divide(q,p,out=np.zeros_like(q),where=p>0).clip(0,1)
  u=target*change(frac,oq)
  trials[name+'Share']=(u,cond(u,target))
  # When Step weakens, preserve the old-state evidence rather than reducing Prefix as much.
  v=target+peak*(ridge-q)*(1-k)
  u=np.minimum(ridge,v)
  trials[name+'Coupled']=(u,cond(u,v))
 if d=='Science':
  target=q+(1-q)*ks['B']
  for name,u in [('Full',ridge),('Peak',change(q,peak*oq))]:
   v=target+peak*(u-q)*(1-ks['B'])
   u=np.minimum(u,v)
   trials['T2'+name]=(u,cond(u,v))
 ref=metrics(q,p,y,c,idx)
 result=dict(domain=d,control=ref,delta_sd=details,val={},uncertainty={},test=False)
 masks=[np.ones_like(hist),~hist,hist]
 refjack=[jackknife(p,c,z,g) for z in masks]
 for key,(u,k) in trials.items():
   v=u+(1-u)*k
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
