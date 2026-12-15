import ast,array,zipfile,hashlib,json,itertools,collections
from pathlib import Path
def read(k):
 with z.open(k+'.npy') as f:
  assert f.read(8)==b'\x93NUMPY\x01\x00'
  d=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode());b=f.read();t=d['descr']
  if t.startswith('<U'):
   n=int(t[2:])*4
   return [b[i:i+n].decode('utf-32-le').rstrip(chr(0)) for i in range(0,len(b),n)]
  return array.array({'<f4':'f','<i4':'i','<i8':'q','<f8':'d'}[t],b)
p=Path('../../../../tmp/claude_scratch/h3_preds/Science.WD.val.npz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(Path('../state_retention_seed43_20261214/config.json').read_text())['pins']['Science']['val_prediction_sha256']
with zipfile.ZipFile(p) as z:
 ids=read('position_id'); assert len(set(ids))==len(ids)==39445
 data=sorted((k.rsplit(':',1)[0],int(k.rsplit(':',1)[1]),y,c) for k,y,c in zip(ids,read('y'),read('c')))
bins=[collections.defaultdict(lambda:[0,0]) for _ in range(2)]
for _,rows in itertools.groupby(data,key=lambda v:v[0]):
 state=0;start=None
 for i,(_,_,y,c) in enumerate(rows):
  if y==0 and start is not None:
   r=bins[1-state][i-start]
   r[c!=state]+=1
  if c!=state:state=c;start=i
out=[]
for b in bins:
 auctot=0;neg=0
 for age in sorted(b,reverse=True):
  n,h=b[age];auctot+=h*(neg+n/2);neg+=n
 total=sum(sum(row) for row in b.values());events=total-neg
 n,h=b[1];first=n+h
 out.append(dict(negative_age=100*auctot/(events*neg),pairs=sum(n*h for n,h in b.values()),counts=[[total,events],[first,h],[total-first,events-h]]))
print(out)
Path('runtime/age_audit.json').write_text(json.dumps(out))
