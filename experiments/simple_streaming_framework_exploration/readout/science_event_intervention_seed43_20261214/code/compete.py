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
 def metrics(x):
  return [round(auc(zip(x[mask],c[mask])),4) for mask in (q>=0,(c==1)|(h==0),(c+h)>0)]
 print('WD',metrics(p))
 for fallback in [0,.5,1]:
  unresolved=np.zeros(len(q),bool)
  for a,b in zip(starts,starts[1:]+[len(rows)]):
   total=0.
   for i in range(a,b):
    prior=total-p[i-1] if i>a else 0
    unresolved[i]=(1-q[i])*prior<1e-6
    total=q[i]+(1-q[i])*total
  z=np.where(unresolved,fallback,e)
  print('fallback',fallback,unresolved.sum())
  for arm,A,B in [('ref',r,z),('slow',r*.1,z*.1),('exclusive',r*(1-z),z*(1-r)),('exslow',.1*r*(1-z),.1*z*(1-r)),('dominant',np.maximum(r-z,0),np.maximum(z-r,0))]:
   out=np.zeros(len(q))
   for a,b in zip(starts,starts[1:]+[len(rows)]):
    P=W=0.
    for i in range(a,b):
     P,W=q[i]+(1-q[i])*(P*(1-A[i])+W*B[i]),(1-q[i])*(P*A[i]+W*(1-B[i]))
     out[i]=P
   print(arm,metrics(out))

