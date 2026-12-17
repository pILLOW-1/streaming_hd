from pathlib import Path
import hashlib,json,numpy as np
here=Path(__file__).resolve().parent
root=Path('/workspace/qwen_relation/results')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def measure(y,x,h):
 y=y==1
 def auc(m):
  a=np.sort(x[y]);b=x[m&~y]
  u=1-(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/(2*len(a))
  v=np.sort(b)
  w=(np.searchsorted(v,a,'left')+np.searchsorted(v,a,'right')).mean()/(2*len(v))
  assert abs(u-w)<1e-11
  return float(u)
 r=float(h[~y].mean());z=auc(np.ones_like(h));pre=auc(~h);post=auc(h)
 assert abs(z-(1-r)*pre-r*post)<1e-10
 return dict(AUROC=z,A_pre=pre,A_post=post,r=r)
def run(dom,x):
 a=root/'error_state_filter_current_step_wd1e2_seed43_20261209'/dom/'CurrentStepFilterWD1e2/test.npz'
 b=root/'qwen_paper_three_seed43_20261216'/'merged'/dom/'ReProbe/test.npz'
 e=root/'oracle_step_saved_seed43_20261215'/dom/'events.npz'
 for f,key in [(a,'testsha'),(b,'rp'),(e,'sha')]:
  assert sha(f)==x[key],f
 with np.load(a) as z:ids,y,c,q,p=[z[k].reshape(-1) for k in ['position_id','y','c','step','prefix']]
 assert len(ids)==len(set(ids))==x['n'] and (y<=c).all() and np.isin([y,c],[0,1]).all()
 with np.load(b) as z:
  keys=z['position_id'].reshape(-1);ix={k:i for i,k in enumerate(keys)}
  assert len(keys)==len(ix)==len(ids) and set(keys)==set(ids)
  order=[ix[k] for k in ids];s=z['score'].reshape(-1)[order].astype(float)
  assert np.array_equal(z['y'].reshape(-1)[order],y)
 with np.load(e) as z:
  assert np.array_equal(ids,z['position_id']) and z['ck']==x['checkpoint']
  q0,r,t=z['prob'].T
 assert np.all((np.array([q0,r,t,q,p,s])>=0)&(np.array([q0,r,t,q,p,s])<=1)) and np.max(abs(q0-q))<.001
 h=np.zeros(len(ids),bool);groups=set();last=None
 for i,k in enumerate(ids):
  g,j=k.rsplit(':',1)
  if g!=last:
   assert g not in groups
   groups.add(g);last=g;prev=-1;seen=False
  assert int(j)>prev;prev=int(j);h[i]=seen;seen=seen or bool(c[i])
 def recur(v):
  last=None;out=np.zeros(len(ids))
  for i,k in enumerate(ids):
   g=k.rsplit(':',1)[0]
   if g!=last:last=g;u=w=0.
   u,w=v[i]+(1-v[i])*(u*(1-r[i])+w*t[i]),(1-v[i])*(u*r[i]+w*(1-t[i]))
   assert v[i]<=u<=1+1e-12 and 0<=w and u+w<=1+1e-12
   out[i]=u
  return out
 err=float(abs(recur(q.astype(float))-p).max())
 wd=dict(step=measure(y,q,h),prefix=measure(c,p,h));step=measure(y,s,h)
 assert err<.001 and abs(step['AUROC']-x['auc'])<1e-6 and abs(100*wd['step']['AUROC']-x['step'])<1e-5
 assert max(abs(100*wd['prefix'][k]-v)for k,v in zip(['AUROC','A_pre','A_post'],x['baseline']))<1e-5
 out=root/here.name/dom;out.mkdir(exist_ok=True)
 f=out/'test.npz'
 if not f.exists():
  (out/'STARTED').touch(exist_ok=False)
  pred=recur(s)
  tmp=f.with_suffix('.tmp.npz')
  np.savez(tmp,position_id=ids,y=y,c=c,step=s,prefix=pred)
  tmp.replace(f)
 with np.load(f) as z:
  for name,v in [('position_id',ids),('y',y),('c',c),('step',s)]:assert np.array_equal(z[name],v)
  pred=z['prefix'];assert np.all((pred>=s)&(pred<=1+1e-12))
  prefix=measure(c,pred,h)
 result=dict(domain=dom,n=len(y),trajectories=len(groups),source=x,wd=wd,test=dict(step=step,prefix=prefix),max_WD_error=err,prediction_SHA256=sha(f),additional_model_replay='WAIVED',model_forward_calls=0)
 (out/'result.json').write_text(json.dumps(result,allow_nan=False))
 print(dom,err,step['AUROC'],prefix,flush=True)
for d,x in json.loads((here/'config.json').read_text()).items():run(d,x)
