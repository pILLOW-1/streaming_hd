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
 x=design(q,p,r,I);adj=np.zeros((2,2,len(q)));cover=np.zeros(len(q))
 for k in range(5):
  with np.load(folder/f'fold{k}.npz') as f:
   h=f['idx'];assert np.allclose(f['pred'],np.stack([q,p,r],1)[h])
  groups=np.unique(g[h]);assert sum(len(I[b])for b in groups)==len(h)
  halves=np.array_split(np.random.default_rng(723+k).permutation(groups),2)
  for A,B in [halves,halves[::-1]]:
   i=np.concatenate([I[b]for b in A]);j=np.concatenate([I[b]for b in B]);cover[j]+=1
   for l,reg in enumerate([.01,.1]):
    for a,(v,t) in enumerate([(q,y),(p,c)]):adj[l,a,j]=fit(x,logit(v),t,i,j,reg)
 assert (cover==1).all()
 out=dict(domain=d,control=metrics(q,p,y,c,I),val={},boundary={},test=False,stage='TRAIN_OOF')
 mask=np.concatenate([np.r_[False,c[i][:-1]]for i in I])&~c
 def event(v):
  a,n=pair(v[c],v[mask]);return float(100*a/n)
 for l,suffix in enumerate(['01','10']):
  u=sig(logit(q)+adj[l,0]);v=sig(logit(p)+adj[l,1])
  for name,a,b in [('Step',np.minimum(u,p),p),('Prefix',q,np.maximum(q,v)),('Both',u,np.maximum(u,v))]:
   key=name+suffix;out['val'][key]=metrics(a,b,y,c,I)
   out['boundary'][key]=event(b)-event(p)
 out['train']=out.pop('val')
 write(root/(d+'.json'),out)
run(sys.argv[1])