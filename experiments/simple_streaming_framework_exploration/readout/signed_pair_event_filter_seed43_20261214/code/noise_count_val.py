import glob,zipfile,ast,array,itertools,os,math
def read(k):
 f=z.open(k+'.npy');assert f.read(8)==b'\x93NUMPY\x01\x00'
 d=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode());b=f.read();t=d['descr']
 if t.startswith('<U'):
  n=int(t[2:])*4
  return [b[i:i+n].decode('utf-32-le').rstrip(chr(0)) for i in range(0,len(b),n)]
 return array.array({'<f4':'f','<i4':'i','<i8':'q','<f8':'d'}[t],b)
def auc(a):
 n=m=s=0
 for v,g in itertools.groupby(sorted(a),lambda x:x[0]):
  l=[i[1] for i in g];p=sum(l);b=len(l)-p;s+=p*(m+b*.5);n+=p;m+=b
 return 100*s/n/m
import json,hashlib
root='experiments/simple_streaming_framework_exploration/readout/'
cfg=json.load(open(root+'state_retention_seed43_20261214/config.json'))['pins']
allres=[]
for d,pin in cfg.items():
 if d in ('Math','Multi-hop'): continue
 path=root+'state_run_consensus_seed43_20261213/runtime/private/'+d+'.npz' if d in ('Math','Multi-hop') else 'tmp/claude_scratch/h3_preds/'+d+'.WD.val.npz'
 assert hashlib.sha256(open(path,'rb').read()).hexdigest()==pin['val_prediction_sha256']
 z=zipfile.ZipFile(path);ids=read('position_id'); assert len(set(ids))==len(ids)
 pr=read('probability')
 data=sorted((k.rsplit(':',1)[0],int(k.rsplit(':',1)[1]),y,c,q,q+x,r) for k,y,c,q,x,r in zip(ids,read('y'),read('c'),pr[::3],pr[1::3],read('rho')))
 assert len(data)==len(ids)
 import numpy as np
 # Per-position false triggers only on truly stable no-new-error steps after onset.
 first=[];repair=[];reentry=[];stable=[];history=[]
 for _,grp in itertools.groupby(data,lambda x:x[0]):
  prev=h=False
  for n,(_,j,y,c,q,p,r) in enumerate(grp):
   first.append(n==0);history.append(h)
   repair.append(bool(prev and not c and not y));reentry.append(bool(h and not prev and c and not y))
   stable.append(bool(h and not y and c==prev))
   prev=c;h=h or c
 q=np.array([x[4] for x in data]); c=np.array([x[3] for x in data]); h=np.array(history,dtype=bool)
 rng=np.random.default_rng(43)
 levels=[0,.01,.05,.10,.20]
 levels=levels+levels[1:]
 runs=12
 rate=np.repeat(levels,runs)
 P=np.zeros(len(rate));W=P.copy()
 ratio=(sum(repair)+sum(reentry))/sum(stable)
 print(d,sum(stable),sum(repair)+sum(reentry),ratio)
 rate[:5*runs]*=ratio
 outs=[]
 for i,v in enumerate(q):
  if first[i]:P=P*0;W=W*0
  flip=np.tile(rng.random(runs),len(levels))<rate
  miss=flip.copy();miss[:5*runs]=False;flip[5*runs:]=False
  R=(repair[i] & ~miss) | (stable[i] & (c[i]==1) & flip)
  E=(reentry[i] & ~miss) | (stable[i] & (c[i]==0) & flip)
  P,W=v+(1-v)*(P*(1.-R)+W*E),(1-v)*(P*R+W*(1.-E))
  outs.append(P)
 def score(x,y):
  o=np.argsort(x);s=x[o];t=y[o]
  boundaries=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1,len(x)]
  positive=np.add.reduceat(t,boundaries[:-1]);negative=np.diff(boundaries)-positive
  return 100*(positive@(negative.cumsum()-negative*.5))/(positive.sum()*negative.sum())
 out=np.array(outs).T
 post=(c==1)|h
 print(d,[[round(float(x),3) for x in np.array([score(a[mask],c[mask]) for a in out]).reshape(len(levels),runs).mean(axis=1)] for mask in (np.ones(len(c),bool),post)])

