def moments(rows):
 import hashlib
 output=[]
 for fold in range(3):
  pair=[[[0,0,0,0] for lag in range(17)] for _ in range(4)]
  n=0
  for r in rows:
   if r['split']!='train' or int(hashlib.sha256(r['question_family_id'].encode()).hexdigest(),16)%3!=fold:continue
   n+=1
   y=r['step_hallucination'];c=r['prefix_hallucination']
   assert len(y)==len(c)==len(r['retained_original_step_ids']) and all(0<=u<=v<=1 for u,v in zip(y,c))
   for a,(x,t) in enumerate([(y,y),(c,c),(y,c),(c,y)]):
    for k,m in enumerate(pair[a]):
     for u,v in zip(x,t[k:]):m[2*int(u)+int(v)]+=1
  assert n>0
  output.append([n,pair])
 return output

from pathlib import Path
import json,hashlib,sys
f=Path(sys.argv[1])
assert hashlib.sha256(f.read_bytes()).hexdigest()=='eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2'
a=json.loads(f.read_bytes())
o={}
for d in ['Math','Multi-hop']:
 rows=a['domains'][d]['records']
 key=[r['sample_id']+':'+str(i) for r in rows if r['split']=='val' for i in r['retained_original_step_ids']]
 o[d]=dict(counts=moments(rows),digest=hashlib.sha256('\n'.join(key).encode()).hexdigest())
print(json.dumps(o))
