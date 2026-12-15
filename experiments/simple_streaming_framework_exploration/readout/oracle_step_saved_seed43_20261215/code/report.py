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
from pathlib import Path
def evals(rows,i,j):
 return [auc((x[i if x[0] else j],x[0]) for x in rows if x[0] or t==2 or x[1]==t) for t in [2,0,1]]
from pathlib import Path
from statistics import mean
base=Path(__file__).resolve().parents[1]
dd=['Logic','Factuality','Science','Math','Multi-hop']
data=[]
for d in dd:
 obj=json.loads((base/'runtime'/f'{d}.json').read_text())
 path=base.parents[3]/'tmp/claude_scratch/wd_test'/f'{d}.npz'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==obj['testsha']
 z=zipfile.ZipFile(path)
 ids,y,c,step,p=map(read,['position_id','y','c','step','prefix'])
 assert len(ids)==len(set(ids))==obj['n']
 last=None;rows=[];missing=0;count=0
 for key,yy,cc,pp in zip(ids,y,c,p):
  name=key.rsplit(':',1)[0]
  if name!=last:h=ever=False;last=name;count+=1
  if yy:ever=True
  if cc and not ever:missing+=1
  rows.append((pp,cc,h));h=h or cc
 assert count==obj['trajectories']
 assert abs(auc(zip(step,y))-obj['step'])<.0001
 assert max(abs(u-v)for u,v in zip([auc((s,v)for s,v,h in rows if v or k==2 or k==h)for k in (2,0,1)],obj['baseline']))<.0001
 assert max(obj['error'])<1e-6
 assert abs(obj['oracle'][1]-(100-50*missing/sum(c)))<.001
 obj['positive_without_step']=missing
 data.append(obj)
out=['# Qwen TEST Step oracle','','Only the current Step prediction is replaced by its target. The two frozen transition heads keep their outputs. This is an offline intervention, not a deployable score. Original IDs, targets, baseline AUROC and reconstructed scores were checked against the WD archive. No layer selection or tuning.']
for title,keys in [('Step',lambda x:(x['step'],100))]+[(s,lambda x,i=i:(x['baseline'][i],x['oracle'][i]))for i,s in enumerate(['Prefix','Prefix A_pre','Prefix A_post'])]:
 a,b=zip(*map(keys,data))
 out+=['','## '+title+' AUROC (%)','','| Configuration | Logic | Fact | Science | Math | Multi-hop | Mean |','|---|---:|---:|---:|---:|---:|---:|']
 for name,vals in [('WD',a),('Oracle Step',b),('Change (pp)',[y-x for x,y in zip(a,b)])]:
  out.append('| '+name+' | '+' | '.join(f'{v:.2f}' for v in [*vals,mean(vals)])+' |')
out+=['','A_pre compares all positive prefixes to negatives before any earlier positive prefix. A_post uses the remaining negatives. Some positive prefixes precede the first positive retained Step, so setting Step to the target does not ensure perfect pre-error ranking.']
r=base/'result';r.mkdir(exist_ok=True)
(r/'index.json').write_text(json.dumps(data,indent=2))
(r/'README.md').write_text('\n'.join(out)+'\n')
print('\n'.join(out))
