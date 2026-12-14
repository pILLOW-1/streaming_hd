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
from pathlib import Path
dest=Path(__file__).resolve().parent.parent
rr=dest/'runtime'
def rd(p):return json.loads(p.read_text(encoding='utf-8-sig'))
staged=rd(rr/'control/STAGED.json')
for k,h in staged.items():assert hashlib.sha256((dest/'code'/k).read_bytes()).hexdigest()==h
info={}
arms=['WD','direct','hard','pair_direct','pair_hard']
for d in ['Logic','Factuality','Science']:
 pin=cfg[d]
 path='tmp/claude_scratch/h3_preds/'+d+'.WD.val.npz'
 assert hashlib.sha256(open(path,'rb').read()).hexdigest()==pin['val_prediction_sha256']
 z=zipfile.ZipFile(path);ids=read('position_id');assert len(set(ids))==len(ids)
 pr=read('probability')
 data=sorted((k.rsplit(':',1)[0],int(k.rsplit(':',1)[1]),y,c,q,q+x,r) for k,y,c,q,x,r in zip(ids,read('y'),read('c'),pr[::3],pr[1::3],read('rho')))
 A=[];nr=ne=0
 for _,grp in itertools.groupby(data,lambda x:x[0]):
  prev=h=0
  for _,j,y,c,q,p,r in grp:
   nr+=int(prev and not y);ne+=int(h and not prev and not y)
   A.append((c,h,p));prev=c;h=h or c
 res=rd(rr/(d+'.json'))
 assert res['events']==[nr,ne] and res['val']==len(data)==len(ids) and res['err']<3e-6
 assert abs(auc((x[4],x[2]) for x in data)-res['step'])<.001
 assert set(res['results'])==set(arms) and all(0<=s<=100 for row in res['results'].values() for s in row.values())
 for j,k in [(2,'overall'),(0,'pre'),(1,'post')]:
  assert abs(auc((p,c) for c,h,p in A if c or h==j or j==2)-res['results']['WD'][k])<.001
 info[d]=res
out=['# Qwen event readout on VAL','', 'Fixed WD layers. Separate domain fits. The WD row was verified against saved scores. Only aggregates retained for the new variants. No TEST or replay.','']
for k in ['step','overall','pre','post','repair','reentry']:
 out+=['## '+dict(step='Step',overall='Prefix',pre='Prefix pre',post='Prefix post',repair='Correction',reentry='Re-entry')[k]+' AUROC (%)','','| Arm | Logic | Fact | Science | Avg |','|---|---:|---:|---:|---:|']
 for arm in arms:
  vals=[v['step'] if k=='step' else v['results'][arm][k] for v in info.values()]
  out.append('| '+arm+' | '+' | '.join('%.3f'%x for x in vals+[sum(vals)/3])+' |')
 out+=['']
for i,event in enumerate(['Correction','Re-entry']):
 for j,rate in enumerate([1,5]):
  out.extend(['## '+event+' recall at '+str(rate)+'% FPR (%)','','| Arm | Logic | Fact | Science | Avg |','|---|---:|---:|---:|---:|'])
  for arm in arms:
   vals=[v['tail'][arm][i][j] for v in info.values()]
   assert all(0<=x<=100 for x in vals)
   out.append('| '+arm+' | '+' | '.join('%.2f'%x for x in vals+[sum(vals)/3])+' |')
  out.append('')
out.append('Empirical ROC points on VAL at or below the indicated FPR. Thresholds are descriptive, not deployment thresholds. No confidence intervals or TEST claims.')
(dest/'result/README.md').write_text('\n'.join(out),encoding='utf8')
(dest/'result/index.json').write_text(json.dumps(dict(scope='VAL only',staged=staged,domains=info),indent=2)+'\n',encoding='utf8')
print('\n'.join(out[14:]))

