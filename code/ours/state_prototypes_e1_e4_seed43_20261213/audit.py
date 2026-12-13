"""Recompute scores from the ordered split and archived predictions. No inference."""
import json,hashlib,numpy as np
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(r,s,d,a):
 cfg=json.loads((s/'config.json').read_bytes())
 dst=r/d/a;rec=json.loads((dst/'CHECKED.json').read_bytes())
 assert rec['source']==sha(s/'proto.py') and rec['split']==sha(s/'SPLIT.json')
 assert rec['arm']==a and rec['domain']==d
 assert [c['layer'] for c in rec['candidates']]==cfg['layers'][d]
 b=max(rec['candidates'],key=lambda c:c['score'])
 assert b==rec['selection']==json.loads((r/d/'FROZEN.json').read_bytes())[a]
 assert b==json.loads((dst/'TEST_STARTED.json').read_bytes())
 assert sha(dst/('layer_%02d'%b['layer'])/'best.pt')==b['checkpoint']
 data=json.loads((s/'SPLIT.json').read_bytes())['domains'][d]['records']
 for part in ['test','val']:
  f=dst/'test.npz' if part=='test' else dst/('layer_%02d'%b['layer'])/'val.npz'
  assert sha(f)==(rec['sha'] if part=='test' else b['val_sha'])
  rows=[i for i in data if i['split']==part]
  ids=[];y=[];c=[];h=[];group=[]
  for j,i in enumerate(rows):
   seen=False
   for k,ys,yp in zip(i['retained_original_step_ids'],i['step_hallucination'],i['prefix_hallucination'],strict=True):
    ids.append(i['sample_id']+':'+str(k));y.append(ys);c.append(yp);h.append(seen);group.append(j);seen=seen or bool(yp)
  y,c,h,g=map(np.asarray,[y,c,h,group])
  with np.load(f,allow_pickle=False) as z:
   assert len(ids)==len(set(ids)) and all(np.array_equal(z[n],v) for n,v in [('position_id',ids),('y',y),('c',c)])
   v=z['v']
  target=rec['test'] if part=='test' else b['val']
  score=v[:,-1]
  pos=(y==0)&(c==1)&h;neg=(c==0)&h
  # Tie-aware rank via unique bins and cumulative negative counts.
  def count(x,ip,im):
   _,ix=np.unique(x,return_inverse=True)
   n=np.bincount(ix[im],minlength=ix.max()+1)
   return np.array([(2*n.cumsum()-n)[ix[ip]].sum(),2*ip.sum()*im.sum()],dtype=np.int64)
  total=count(score,pos,neg);same=np.zeros(2,np.int64)
  for i in np.intersect1d(g[pos],g[neg]):
   z=g==i;same+=count(score[z],pos[z],neg[z])
  x,n=total-same
  assert n==2*target['cross_pairs'] and abs(x/n-target['cross'])<1e-10
  if a in ['E3','E4']:
   for col,(key,label) in enumerate([('step',y),('prefix',c)]):
    for j,mask in enumerate([np.ones_like(h),~h,h]):
     x,n=count(v[:,col],label==1,(label==0)&mask)
     assert abs(x/n-target[key][j])<1e-10
 rec.update(status='ACCEPTED',independent='Recomputed from saved predictions and split. Model replay waived by instruction.',audit_sha=sha(s/'audit.py'))
 return rec
