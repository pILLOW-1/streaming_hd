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
 group=np.cumsum(np.isin(np.arange(len(q)),starts))-1
 rng=np.random.default_rng(43)
 boot=rng.multinomial(len(starts),np.ones(len(starts))/len(starts),size=500)
 def dist(x,mask):
  t=x[mask];o=np.argsort(t);s=t[o];g=group[mask][o];y=c[mask][o]
  bd=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
  vals=[]
  for w in np.array_split(boot,25):
   z=w[:,g]
   pos=np.add.reduceat(z*y,bd,axis=1);neg=np.add.reduceat(z*(1-y),bd,axis=1)
   vals.extend(100*np.sum(pos*(neg.cumsum(1)-neg*.5),axis=1)/(pos.sum(1)*neg.sum(1)))
  return np.array(vals)
 print('trajectories',len(starts))
 for scale in [.025,.05,.1,.2,.4,.6,1.]:
  out=np.zeros(len(q))
  for a,b in zip(starts,starts[1:]+[len(rows)]):
   P=W=0.
   for i in range(a,b):
    P,W=q[i]+(1-q[i])*(P*(1-scale*r[i])+W*scale*e[i]),(1-q[i])*(P*scale*r[i]+W*(1-scale*e[i]))
    out[i]=P
  print(scale,[float(v) for v in metrics(out)])
  if scale==.1:
   for mask in (q>=0,(c==1)|(h==0),(c+h)>0):
    print('interval',np.quantile(dist(out,mask)-dist(p,mask),[.025,.975]))

