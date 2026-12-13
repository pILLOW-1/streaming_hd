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
 def cond(u,v):return np.divide(v-u,1-u,out=np.zeros_like(u),where=u<1).clip(0,1)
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
 assert len(set(tr[a]['question_family_id'] for a in order))==len(order)
 h=np.concatenate([np.maximum.accumulate(np.r_[False,tc[i][:-1]]) for i in train_idx])
 k=cond(tq,tp)
 X=channels(tq,tp,trho,train_idx)
 def rank(indices,valid,same):
  rng=np.random.default_rng(743)
  us=[i[h[i]&tc[i]&~ty[i]] for i in indices]
  rs=[i[h[i]&~tc[i]] for i in indices]
  if same:
   ok=[a for a in range(len(us)) if len(us[a]) and len(rs[a])]
   assert len(ok)>=2
   a=rng.choice(ok,12000);b=a
  else:
   a=rng.choice([j for j,v in enumerate(us) if len(v)],12000)
   b=rng.choice([j for j,v in enumerate(rs) if len(v)],12000)
  u=np.array([us[j][int(z*len(us[j]))] for j,z in zip(a,rng.random(len(a)))])
  r=np.array([rs[j][int(z*len(rs[j]))] for j,z in zip(b,rng.random(len(b)))])
  if not same:u,r=u[a!=b],r[a!=b]
  pool=np.concatenate(indices)
  x=(X-X[pool].mean(0))/X[pool].std(0).clip(.05)
  x=x.clip(-4,4)
  delta=x[u]-x[r]
  offset=logit(k[u])-logit(k[r])
  beta=np.zeros(x.shape[1])
  for _ in range(14):
   pred=sig(offset+delta@beta)
   reg=.08*len(pred)
   step=np.linalg.solve(delta.T@((pred*(1-pred))[:,None]*delta)+reg*np.eye(len(beta)),delta.T@(1-pred)-reg*beta)
   beta+=step
   if np.linalg.norm(step)<1e-7:break
  return (x[valid]@beta).clip(-2,2)
 result=dict(domain=d,train={},test=False,folds=[])
 for num,fold in enumerate(np.array_split(np.random.default_rng(43).permutation(len(order)),5)):
  with np.load(base/cfg['cross']/d/f'fold{num}.npz') as f:
   ids=f['idx']
   assert np.array_equal(ids,np.concatenate([train_idx[i] for i in fold]))
   assert np.array_equal(f['pred'][:,0],tq[ids])
  pred={key:np.zeros(len(tq)) for key in ('Cross','Within')}
  for side in range(2):
   indices=[train_idx[i] for i in fold[side::2]]
   valid=np.concatenate([train_idx[i] for i in fold[1-side::2]])
   assert not np.intersect1d(np.concatenate(indices),valid).size
   for key in pred:pred[key][valid]=rank(indices,valid,key=='Within')
  J=np.split(np.arange(len(ids)),np.cumsum([len(train_idx[i]) for i in fold])[:-1])
  def get(v):return np.array(metrics(tq[ids],v,ty[ids],tc[ids],J))
  ref=get(tp[ids])
  stats={}
  pred['Both']=.5*(pred['Cross']+pred['Within'])
  for key,diff in pred.items():
   revised=np.where((k==0)|(k==1),k,sig(logit(k)+.5*diff))
   stats[key]=(get((tq+(1-tq)*revised)[ids])-ref).tolist()
  result['folds'].append(stats)
 for key in stats:
  v=np.array([z[key] for z in result['folds']])
  result['train'][key]=dict(avg=v.mean(0).tolist(),positive=(v>0).sum(0).tolist(),advance=bool((v[:,3].mean()>0) and (v[:,4].mean()>=-.2) and (v[:,5].mean()>=.5) and (v[:,6].mean()>=.5) and ((v[:,5]>0).sum()>=4) and ((v[:,6]>0).sum()>=4)))
 write(root/(d+'.json'),result)
run(sys.argv[1])
