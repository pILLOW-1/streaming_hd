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
 if d!='Science': continue
 path=root+'state_run_consensus_seed43_20261213/runtime/private/'+d+'.npz' if d in ('Math','Multi-hop') else 'tmp/claude_scratch/h3_preds/'+d+'.WD.val.npz'
 assert hashlib.sha256(open(path,'rb').read()).hexdigest()==pin['val_prediction_sha256']
 z=zipfile.ZipFile(path);ids=read('position_id'); assert len(set(ids))==len(ids)
 pr=read('probability')
 data=sorted((k.rsplit(':',1)[0],int(k.rsplit(':',1)[1]),y,c,q,q+x,r) for k,y,c,q,x,r in zip(ids,read('y'),read('c'),pr[::3],pr[1::3],read('rho')))
 assert len(data)==len(ids)
 import numpy as np
 starts=[];rows=[]
 for _,grp in itertools.groupby(data,lambda x:x[0]):
  P=W=prev=h=0;starts.append(len(rows))
  for _,j,y,c,q,p,r in grp:
   den=(1-q)*W;num=p-q-(1-q)*P*(1-r)
   e=max(0,min(1,num/den)) if den>1e-10 else 0
   u=prev and not y;v=h and not prev and not y
   rows.append((q,p,r,e,c,h,1 if u and not c else 2 if u else 3 if v and c else 4 if v else 0))
   P,W=p,(1-q)*(P*r+W*(1-e))
   prev=c;h=h or c
 q,p,r,e,c,h,k=np.array(rows).T
 rng=np.random.default_rng(43);B=32
 M=np.zeros((len(rows),B*2+2),bool)
 for a,b in zip(starts,starts[1:]+[len(rows)]):
  for key in (1,3):
   pos=np.flatnonzero(k[a:b]==key)+a;neg=np.flatnonzero(k[a:b]==key+1)+a
   n=min(len(pos),len(neg))
   if n:
    for j in range(B):
     M[rng.choice(pos,n,replace=False),j]=1;M[rng.choice(neg,n,replace=False),B+j]=1
 assert (M[:,:2*B].sum(0)==M[:,0].sum()).all()
 print('matched per arm',M[:,0].sum())
 R=np.where(M,(k==1)[:,None],r[:,None]);E=np.where(M,(k==3)[:,None],e[:,None])
 R[k>=3]=r[k>=3,None];E[k<=2]=e[k<=2,None]
 R[:,-2]=0;E[:,-2]=0
 # Negative control, close both heads whenever state is stable offline.
 stable=(k==2)|(k==4)
 R[~stable,-2]=r[~stable];E[~stable,-2]=e[~stable]
 R[:,-1]=r*.1;E[:,-1]=e*.1
 out=np.zeros_like(R)
 for a,b in zip(starts,starts[1:]+[len(rows)]):
  P=W=0
  for i in range(a,b):
   P,W=q[i]+(1-q[i])*(P*(1-R[i])+W*E[i]),(1-q[i])*(P*R[i]+W*(1-E[i]))
   out[i]=P
 def score(x,y):
  o=np.argsort(x);s=x[o];t=y[o]
  boundaries=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1,len(x)]
  pos=np.add.reduceat(t,boundaries[:-1]);neg=np.diff(boundaries)-pos
  return 100*(pos@(neg.cumsum()-neg*.5))/(pos.sum()*neg.sum())
 for mask in [q>=0,(c+h)>0]:
  scores=np.array([score(x[mask],c[mask]) for x in out.T])
  print('WD, hits, stable, paired diff quantiles, stable both closed, global 0.1',score(p[mask],c[mask]),scores[:B].mean(),scores[B:2*B].mean(),np.quantile(scores[B:2*B]-scores[:B],[.05,.95]),scores[-2:])

