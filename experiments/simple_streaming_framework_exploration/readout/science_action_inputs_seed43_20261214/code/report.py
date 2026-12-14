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

from pathlib import Path
dest=Path(__file__).resolve().parent.parent
rr=dest/'runtime'
def rd(p):return json.loads(p.read_text(encoding='utf-8-sig'))
for f,H in rd(rr/'control/STAGED.json').items():assert hashlib.sha256((dest/'code'/f).read_bytes()).hexdigest()==H
res=rd(rr/'Science.json')
assert res['layer']==47 and len(data)==res['val'] and res['events']==[int(((k==1)|(k==2)).sum()),int(((k==3)|(k==4)).sum())] and res['err']<3e-6
assert abs(auc((x[4],x[2]) for x in data)-res['step'])<.001
scores=res['results']
old=dest.parent/'science_action_softmax_seed43_20261214/result/index.json'
res['E0_source']=hashlib.sha256(old.read_bytes()).hexdigest()
assert res['E0_source']=='b9793369737acfbb9c84609647bb513f618590270faed502f15d5ed60d943da6'
base=rd(old)
assert base['q_train_sha']==res['q_train_sha'] and base['pin']==pin['val_prediction_sha256']
assert len(res['errors'])==3 and max(res['errors'])<.001
assert base['results']['WD']==scores['WD'] and base['step']==res['step']
scores['E0']=base['results']['softmax']
res['best']['E0']=base['best']['softmax']
arms=['WD','slow05','E0','E1','E2','E3','E4']
assert set(scores)==set(arms)
assert np.allclose(metrics(p),[scores['WD'][s] for s in ['overall','pre','post']],atol=.001)
X=np.zeros_like(q)
for a,b in zip(starts,starts[1:]+[len(q)]):
 P=W=0.
 for i in range(a,b):
  P,W=q[i]+(1-q[i])*(P*(1-r[i]*.05)+W*e[i]*.05),(1-q[i])*(P*r[i]*.05+W*(1-e[i]*.05))
  X[i]=P
assert np.allclose(metrics(X),[scores['slow05'][s] for s in ['overall','pre','post']],atol=.001)
for arm,x in [('WD',p),('slow05',X)]:
 flip=(x>=.5)!=(np.roll(x,1)>=.5)
 res['best'][arm]=dict(stable_flips=int((flip&((k==2)|(k==4))).sum()),hits=int((flip&((k==1)|(k==3))&((x>=.5)==c)).sum()))
out=['# Three-action inputs on Qwen Science VAL','','Fixed WD Step and layer 47. No TEST. Event AUROC is conditional on the relevant prior state and a negative Step. All Prefix positives are compared with negatives before or after a prior positive.','']
for key,title in zip(['step','overall','pre','post','repair','reentry'],['Step','Prefix','Prefix pre','Prefix post','Correction','Re-entry']):
 out+=['## '+title+' AUROC (%)','','| Arm | Science |','|---|---:|']
 for name in arms:
  v=res['step'] if key=='step' else scores[name][key]
  assert 0<=v<=100
  out.append(f'| {name} | {v:.3f} |')
 out+=['']
out+=['## Crossings at 0.5','','| Arm | Epoch | Flips on 25,921 stable positions | Correct crossings on 5,182 changes |','|---|---:|---:|---:|']
for name in arms:
 z=res['best'][name]
 print(name,scores[name],z)
 out.append('| {} | {} | {} | {} |'.format(name,z.get('epoch',''),z['stable_flips'],z['hits']))
flip=(q>=.5)!=(np.roll(q,1)>=.5)
res['step_only_prefix']=dict(metrics=metrics(q),stable_flips=int((flip&((k==2)|(k==4))).sum()),hits=int((flip&((k==1)|(k==3))&((q>=.5)==c)).sum()))
print(res['step_only_prefix'])
out+=['','## Step-only check','','Setting repair to one and re-entry to zero yields Prefix = Step. This control gives %.2f overall, %.2f pre and %.2f post. E3 and E4 match those aggregate scores to two decimals. This does not establish identical predictions or the cause.' % tuple(metrics(q))]
res['pin']=pin['val_prediction_sha256']
res['trajectories']=len(starts)
(dest/'result/index.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8')
(dest/'result/README.md').write_text('\n'.join(out)+'\n',encoding='utf8')


