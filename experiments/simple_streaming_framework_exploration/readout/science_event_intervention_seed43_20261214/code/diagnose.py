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
 arms='WD repair_hits repair_stable repair_both return_hits return_stable return_both hits stable both early late'.split()
 A=[];err=0;counts=[0]*4
 for _,grp in itertools.groupby(data,lambda x:x[0]):
  age=prev=h=0;P=W=0;states=[(0,0)]*len(arms)
  for _,j,y,c,q,p,r in grp:
   R=int(prev and not c and not y);E=int(h and not prev and c and not y)
   den=(1-q)*W;num=p-q-(1-q)*P*(1-r)
   e=max(0,min(1,num/den)) if den>1e-10 else 0
   u=prev and not y; v=h and not prev and not y
   if u or v:counts[0 if R else 1 if u else 2 if E else 3]+=1
   rh=1 if R else r;rs=0 if u and not R else r;eh=1 if E else e;es=0 if v and not E else e
   rb=R if u else r;eb=E if v else e
   gates=[(r,e),(rh,e),(rs,e),(rb,e),(r,eh),(r,es),(r,eb),(rh,eh),(rs,es),(rb,eb),(rb if age==1 else r,e),(rb if age>1 else r,e)]
   states=[(q+(1-q)*(a*(1-i)+b*j),(1-q)*(a*i+b*(1-j))) for (a,b),(i,j) in zip(states,gates)]
   err=max(err,abs(states[0][0]-p))
   A.append((c,h,*[s[0] for s in states]))
   P,W=p,(1-q)*(P*r+W*(1-e))
   age=age+1 if c else 0
   prev=c;h=h or c
 assert err<3e-6
 print(d,counts,err)
 for i,k in enumerate(arms,2):
  print(k,[round(auc((x[i],x[0]) for x in A if x[0] or j==2 or x[1]==j),3) for j in [2,0,1]])

