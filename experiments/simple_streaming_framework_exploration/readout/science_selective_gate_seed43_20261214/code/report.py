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
 
arms=['WD','fixed0.05','fixed0.1','risk','risk_05','risk_rho','risk_eta','all','all_05','all_rho','all_eta']
from pathlib import Path
dest=Path(__file__).resolve().parent.parent
rr=dest/'runtime'
def rd(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def verify(X):
 stable=(k==2)|(k==4)
 ev=(k==1)|(k==3)
 old=np.roll(X,1)
 flip=(old>=.5)!=(X>=.5)
 return [*metrics(X),int(stable.sum()),int(ev.sum()),int(flip[stable].sum()),int((flip&ev&((X>=.5)==c)).sum()),float(np.abs(X-old)[stable].mean())]
def extra(x):
 old=np.roll(x,1)
 out=[]
 for hit,stay,direction in [(1,2,-1),(3,4,1)]:
  mask=(k==hit)|(k==stay)
  move=(x-old)*direction
  out.append(dict(event=hit,change_auc=round(auc(zip(move[mask],(k==hit)[mask])),4),avg_event=float(np.mean(move[k==hit])),avg_stable=float(np.mean(move[k==stay])),crossings={str(th):[int((((old>=th)!=(x>=th))&(k==stay)).sum()),int((((old>=th)!=(x>=th))&(k==hit)&((x>=th)==c)).sum())] for th in [.3,.5,.7]}))
 return out
extra_checks={}
checks={}
for key,rate in zip(arms,[1,.05,.1]):
 X=np.zeros_like(q)
 for a,b in zip(starts,starts[1:]+[len(q)]):
  P=W=0.
  for i in range(a,b):
   P,W=q[i]+(1-q[i])*(P*(1-r[i]*rate)+W*e[i]*rate),(1-q[i])*(P*r[i]*rate+W*(1-e[i]*rate))
   X[i]=P
 checks[key]=verify(X);extra_checks[key]=extra(X);print(extra_checks[key])
 print(key,checks[key])
idx=(k>0)
slope=(1-q[idx])*(1-r[idx]-e[idx])
sensitivity=dict(n=int(idx.sum()),negative=int((slope<0).sum()),median=float(np.median(slope)),median_slow=float(np.median((1-q[idx])*(1-.05*(r[idx]+e[idx])))))
print(sensitivity)
factor=np.maximum(1,r+e)
X=np.zeros_like(q)
for a,b in zip(starts,starts[1:]+[len(q)]):
 P=W=0.
 for i in range(a,b):
  ar,br=r[i]/factor[i],e[i]/factor[i]
  P,W=q[i]+(1-q[i])*(P*(1-ar)+W*br),(1-q[i])*(P*ar+W*(1-br))
  X[i]=P
cap=verify(X)
print('cap',cap)
controls={}
for rate in [1.,.05,.1]:
 # Offline moment matching only. Never select a detector from this counterfactual.
 ar,br=r.mean()*rate,e.mean()*rate
 X=np.zeros_like(q)
 for a,b in zip(starts,starts[1:]+[len(q)]):
  P=W=0.
  for i in range(a,b):
   P,W=q[i]+(1-q[i])*(P*(1-ar)+W*br),(1-q[i])*(P*ar+W*(1-br))
   X[i]=P
 controls[str(rate)]=dict(rho=float(ar),eta=float(br),prefix=metrics(X))
 print('constant',controls[str(rate)])
if not (rr/'Science.json').exists():raise SystemExit
for f,H in rd(rr/'control/STAGED.json').items():assert hashlib.sha256((dest/'code'/f).read_bytes()).hexdigest()==H
res=rd(rr/'Science.json')
assert res['layer']==47 and len(data)==res['val'] and res['events']==[int(((k==1)|(k==2)).sum()),int(((k==3)|(k==4)).sum())] and res['err']<3e-6
assert abs(auc((x[4],x[2]) for x in data)-res['step'])<.001
scores=res['results']
assert set(scores)==set(arms)
for key,check in checks.items():
 assert np.allclose(check,[scores[key][s] for s in 'overall pre post stable events stable_flips correct_flips stable_move'.split()],atol=.001)
out=['# Qwen Science VAL · Selective updates','','Frozen Step and original WD rates. The two learned multipliers only use retained current and preceding steps. Mean calibration is on the TRAIN holdout, so realized VAL rates can differ. Re-entry reconstructed from saved WD outputs, set to zero at negligible recovered mass. No TEST.','']
for key,title in zip(['step','overall','pre','post','repair','reentry'],['Step','Prefix','Prefix pre','Prefix post','Correction','Re-entry']):
 out+=['## '+title+' AUROC (%)','','| Arm | Science |','|---|---:|']
 for name in arms:
  z=scores[name]
  v=res['step'] if key=='step' else z[key]
  assert 0<=v<=100
  out.append(f'| {name} | {v:.3f} |')
 out+=['']
out+=['## Threshold diagnostics','','Eligible positions have a prior unresolved or recovered state and no new Step error. Stable flips count threshold crossings in either direction. Event hits require a crossing in the correct direction. Threshold 0.5.','','| Arm | Stable flips (%) | Event hits (%) | Stable mean absolute change |','|---|---:|---:|---:|']
for name in arms:
 z=scores[name]
 print(name,*[round(z[i],3) for i in 'overall pre post repair reentry'.split()],z['stable_flips'],z['correct_flips'])
 out.append(f"| {name} | {100*z['stable_flips']/z['stable']:.2f} | {100*z['correct_flips']/z['events']:.2f} | {z['stable_move']:.4f} |")
res['cap']=dict(zip('overall pre post stable events stable_flips correct_flips stable_move'.split(),cap));res['sensitivity']=sensitivity;res['offline_mean_controls']=controls
out+=['','## Offline mean-rate control','','Unlabeled VAL means are diagnostic only. Columns show Prefix AUROC (%).','','| Scale | Overall | Pre | Post |','|---|---:|---:|---:|']
for key,row in controls.items():out.append('| '+key+' | '+' | '.join('%.3f'%v for v in row['prefix'])+' |')
res['pin']=pin['val_prediction_sha256']
res['trajectories']=len(starts);res['control_change']=extra_checks
out+=['','## Interpretation','','Holding prior total error mass fixed, the coefficient on the previous unresolved probability is (1 − q)(1 − ρ − η). It was negative at 30,681 of 31,103 eligible steps. Dividing both rates by max(1, ρ + η) gave 74.57 overall, 92.89 pre and 64.88 post. A negative coefficient describes sensitivity, not an observed state flip.','','The risk-calibrated gates improved over WD by 2.44 pp overall and 2.62 pp post. A uniform multiplier of 0.05 achieved most of this gain. Correctly directed threshold crossings dropped from 391 to 56 of 5,182 true changes. Better ranking alone does not establish timely tracking. All comparisons are exploratory.']
(dest/'result/index.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8')
(dest/'result/README.md').write_text('\n'.join(out)+'\n',encoding='utf8')






