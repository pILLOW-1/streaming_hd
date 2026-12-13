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
  tq,tp,_=f['pred'].T
  order=list(dict.fromkeys(i.rsplit(':',1)[0] for i in f['position_id']))
  assert np.array_equal(f['position_id'],[v+':'+str(k) for v in order for k in tr[v]['retained_original_step_ids']])
 ty,tc=[np.array([v for a in order for v in tr[a][j+'_hallucination']],bool) for j in ['step','prefix']]
 lengths=[len(tr[a]['retained_original_step_ids']) for a in order]
 train_idx=np.split(np.arange(len(ty)),np.cumsum(lengths)[:-1])
 def sig(v):return 1/(1+np.exp(-np.clip(v,-40,40)))
 def logit(v):
  u=v.clip(1e-6,1-1e-6);return np.log(u/(1-u))
 def design(a,b,idx):
  k=cond(a,b);x=[]
  for i in idx:
   prev=np.r_[0,b[i][:-1]];peak=np.maximum.accumulate(prev)
   hx=1-np.cumprod(1-np.r_[0,a[i][:-1]])
   x.append(np.stack([prev,peak,hx,a[i]-np.r_[0,a[i][:-1]],b[i]-prev],1))
  return np.column_stack([np.ones(len(a)),logit(a),logit(k),np.concatenate(x)])
 tx=design(tq,tp,train_idx);vx=design(q,p,idx)
 def adjust(orig,target,sel,cols,weighted,v0):
  x=tx[sel][:,cols];vt=vx[:,cols]
  mean=x.mean(0);sd=np.maximum(x.std(0),.01)
  mean[0]=0;sd[0]=1
  x=((x-mean)/sd).clip(-5,5);vt=((vt-mean)/sd).clip(-5,5)
  z=logit(orig[sel]);t=target[sel]
  w=np.repeat(1/np.sqrt(lengths),lengths)[sel] if weighted else np.ones(len(t))
  w/=w.mean()
  coef=np.zeros(x.shape[1])
  for _ in range(15):
   pred=sig(z+x@coef)
   grad=x.T@(w*(t-pred))-50*coef
   cov=x.T@((w*pred*(1-pred))[:,None]*x)+50*np.eye(len(coef))
   step=np.linalg.solve(cov,grad);coef+=step
   if np.linalg.norm(step)<1e-7:break
  return np.where((v0==0)|(v0==1),v0,sig(logit(v0)+.5*(vt@coef).clip(-3,3)))
 trials={'Anchor':(ridge,ks['B'])}
 for a in 'ABCDE':
  u=adjust(tq,ty,np.ones(len(ty),bool),[0,1] if a in 'AB' else list(range(8)),a=='E',ridge)
  k=ks['B']
  if a in 'BDE':k=adjust(cond(tq,tp),tc,~ty,[0,2] if a=='B' else list(range(8)),a=='E',k)
  trials[a]=(u,k)
 ref=metrics(q,p,y,c,idx)
 result=dict(domain=d,control=ref,val={},uncertainty={},test=False)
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
