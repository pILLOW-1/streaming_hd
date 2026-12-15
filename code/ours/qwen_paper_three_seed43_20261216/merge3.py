from pathlib import Path
import sys,json,time,shutil,hashlib
r=Path('/workspace/qwen_relation/results/qwen_paper_three_seed43_20261216')
slot=sys.argv[1]
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(a,b,h):
 if b.exists():assert sha(b)==h;return
 t=b.with_suffix('.tmp'+slot)
 shutil.copyfile(a,t);assert sha(t)==h;t.replace(b)
def rank(z):
 a=z['metrics'];return a['AUROC'],a['AP'],-a['BCE']
for dom in sys.argv[2:]:
 for k in ['RSP','InternalMonologue','ReProbe']:
  d=r/'merged'/dom/k
  src=Path('/tmp/paper3')/dom/k
  for base in ([r/dom/k] if slot=='1' else [])+[src]:
   for f in base.glob('*/DONE.json'):
    q=d/f.parent.name
    if (q/'DONE.json').exists():continue
    z=json.loads(f.read_text());assert int(q.name)==z['layer']
    q.mkdir(parents=True,exist_ok=True)
    copy(f.parent/'val.npz',q/'val.npz',z['VAL_SHA256'])
    copy(f,q/'DONE.json',sha(f))
  a=[json.loads(f.read_text()) for f in d.glob('*/DONE.json')]
  w=max(a,key=lambda z:(rank(z),-z['layer'])) if a else None
  print(dom,k,len(a),w and w['layer'],flush=True)
  if len(a)==64:
   for base in ([r/dom/k] if slot=='1' else [])+[src]:
    i=str(w['layer']);p=base/i/'best.pt'
    if p.exists():copy(p,d/i/'best.pt',w['checkpoint_SHA256'])
