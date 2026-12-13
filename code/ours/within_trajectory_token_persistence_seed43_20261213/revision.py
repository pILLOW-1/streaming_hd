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
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
def train(d):
 from feature_inputs import Inputs,m
 import source_cache
 m.setup()
 if d=='Science':
  source_cache.ROOT=root
  (root/'control').mkdir(exist_ok=True)
  source_cache.build(0)
 X=Inputs(d,cfg['layers'][d],['train','val'])
 tr,va=X.data['train'],X.data['val']
 assert not set(tr.group)&set(va.group)
 print('INPUT_OK',len(tr.y),len(va.y),flush=True)
 def batches(part):
  from feature_inputs import prefetched,select_retained
  for j,(row,bits) in enumerate(prefetched(X.data[part].records,X.source)):
   if j%100==0:print(part,j,flush=True)
   sid=row['sample_id'];path,offset,origin,spans,length=X.source[sid]
   spans=select_retained(spans,row['retained_original_step_ids'])
   sizes=np.array([b-a for a,b in spans],int)
   assert sizes.min()>0 and all(0<=a-origin<b-origin<=len(bits) for a,b in spans)
   raw=np.concatenate([bits[a-origin:b-origin] for a,b in spans])
   h=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).to('cuda').float()
   n=torch.as_tensor(sizes,device='cuda')
   yield h,n
 def getmean(h,n):return torch.segment_reduce(h,'mean',lengths=n)
 path=root/(d+'_private.npz')
 if path.exists():
  with np.load(path) as fit:W,mean,scale=[fit[k] for k in ('W','mean','scale')]
  assert W.shape==(5120,3) and np.isfinite(W).all() and np.all(scale>0)
 else:
  mat=np.empty((len(tr.y),5120),np.float32)
  end=0;groups=[]
  for h,n in batches('train'):
   k=end+len(n);mat[end:k]=getmean(h,n).cpu().numpy();groups.append(np.arange(end,k));end=k
  assert end==len(mat) and np.isfinite(mat).all()
  del h
  y=np.asarray(tr.y,bool);c=np.asarray(tr.c,bool)
  prev=np.concatenate([np.r_[False,c[i][:-1]]for i in groups])
  hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]])for i in groups])
  pos=prev&c&~y;neg=hist&~c
  assert np.all(~y|c)
  mean=mat.mean(0,dtype=np.float64).astype('f')
  scale=mat.std(0,dtype=np.float64).clip(.00001).astype('f')*np.sqrt(5120.)
  mat-=mean;mat/=scale
  def solve(mask,label,within):
   # Equal total target weight for either class in a matched trajectory.
   select=[];rhs=[];weight=[];mu=[];used=0
   for i in groups:
    sel=i[mask[i]];t=label[sel].astype(float)
    if not len(t) or (within and (t.min()==t.max())):continue
    used+=1
    if within:
     w=np.where(t>0,.5/t.sum(),.5/(len(t)-t.sum()))
     mu.append(np.sum(mat[sel]*w[:,None],0).astype('f'))
     weight.extend(w*len(t));rhs.extend(2*t-1)
    else:
     weight.extend(np.ones(len(t)));rhs.extend(t)
    select.extend(sel)
   assert used>1
   sel=np.asarray(select);w=np.array(weight,'f');t=np.array(rhs,'f')
   if not within:t=2*(t-t.mean())
   A=torch.eye(5120,device='cuda')*10
   B=torch.zeros(5120,device='cuda')
   if within:
    lengths=[int(mask[i].sum()) for i in groups if np.any(mask[i]&label[i]) and np.any(mask[i]&~label[i])]
    idx=np.repeat(np.arange(used),lengths);mu=np.stack(mu);assert len(idx)==len(sel)
   for j in range(0,len(sel),4096):
    sl=slice(j,j+4096)
    z=mat[sel[sl]]
    if within:z-=mu[idx[sl]]
    x=torch.as_tensor(z,device='cuda')
    v=torch.as_tensor(w[sl],device='cuda')
    A.addmm_(x.T,x*v[:,None]);B.addmv_(x.T,v*torch.as_tensor(t[sl],device='cuda'))
   print('ridge',used,len(sel),flush=True)
   return torch.cholesky_solve(B[:,None],torch.linalg.cholesky(A)).flatten().cpu().numpy()
  W=np.stack([solve(pos|neg,pos,True),solve(pos|neg,pos,False),solve(np.ones_like(y),y,False)],1)
  scores=mat@W
  sd=scores.std(0).clip(.0001);W/=sd
  assert np.isfinite(W).all()
  np.savez(root/(d+'_private.npz'),W=W,mean=mean,scale=scale)
  del mat
 bias=torch.as_tensor(mean@(W/scale[:,None]),device='cuda')
 weights=torch.as_tensor(W/scale[:,None],device='cuda')
 rows=[]
 for h,n in batches('val'):
  v=(h.double()@weights.double()-bias.double()).float()
  col=getmean(v,n)
  i=torch.repeat_interleave(torch.arange(len(n),device='cuda'),n,output_size=len(v))
  order=torch.arange(len(v),device='cuda')-(n.cumsum(0)-n)[i]
  early=2*order<n[i];late=2*order>=n[i]-1
  def part(mask):
   return torch.segment_reduce(v[:,:1]*mask[:,None],'sum',lengths=n)/((n+1)//2)[:,None]
  rows.append(torch.cat([col,part(early),part(late),torch.segment_reduce(v[:,:1],'max',lengths=n),torch.segment_reduce(v[:,:1],'min',lengths=n)],1).cpu().numpy())
 data=np.concatenate(rows)
 assert len(data)==len(va.keys) and np.isfinite(data).all()
 return va,data
def predict(q,p,rho,I,va,data):
 _,b=design(q,p,rho,I)
 a,g,s,f,t,hi,lo=data.T
 for name,z in zip(cfg['variants'],[0,a,g,f,t,t-f,hi,lo,.5*(a+g),a]):
  u=q if name!='Joint' else expit(logit(q)+.35*s)
  yield name,u,np.maximum(u,expit(logit(b)+.45*z))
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
 va=params[0]
 assert ids==list(va.keys) and np.array_equal(va.y,y) and np.array_equal(va.c,c)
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