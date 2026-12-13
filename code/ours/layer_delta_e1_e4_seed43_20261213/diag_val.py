import numpy as np,json,hashlib
from pathlib import Path
def rd(p):return json.loads(p.read_text())
def pairs(pos,neg):
 n=np.sort(neg)
 return np.array([(n.searchsorted(pos,'left')+n.searchsorted(pos,'right')).sum()/2,len(pos)*len(n)])
def auc(v):return float(v[0]/v[1]) if v[1] else None
def run(r,s,d,a,mode):
 old=r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2'
 out=r/d/a if a!='WD' else old
 l=rd(old/'FROZEN.json')['layer']
 if mode=='fixed':
  leaf=out/f'layer_{l:02d}_k1'
  if not (leaf/'DONE.json').exists():return
  t=rd(leaf/'DONE.json')
 else:
  if not (out/'FROZEN.json').exists():return
  t=rd(out/'FROZEN.json')
  leaf=out/("layer_%02d"%t['layer']+('_k'+str(t['gap']) if a!='WD' else ''))
 f=leaf/'val.npz'
 if a=='WD' and not f.exists():return dict(status='not_saved',layer=l,metrics=t['metrics'],rho=t['val_correction_rho']['AUROC'])
 assert hashlib.sha256(f.read_bytes()).hexdigest()==t['val_prediction_sha256']
 rows=[x for x in rd(s/'SPLIT.json')['domains'][d]['records'] if x['split']=='val']
 with np.load(f)as z:
  assert np.array_equal(z['position_id'],[x['sample_id']+':'+str(i) for x in rows for i in x['retained_original_step_ids']])
  y,c=z['y'],z['c'];q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  for v,k in [(y,'step'),(c,'prefix')]:assert np.array_equal(v,[j for x in rows for j in x[k+'_hallucination']])
 prior=np.zeros(len(y),bool);slices=[];o=0
 for x in rows:
  e=o+len(x['retained_original_step_ids']);prior[o+1:e]=np.maximum.accumulate(c[o:e-1]);slices.append(slice(o,e));o=e
 u=(y==0)&(c==1)&prior;v=(c==0)&prior
 tot=pairs(p[u],p[v]);within=sum(pairs(p[i][u[i]],p[i][v[i]]) for i in slices)
 z=dict(layer=t['layer'],gap=t.get('gap'),epoch=t['epoch'],rho=t['val_correction_rho']['AUROC'],cross=auc(tot-within),same=auc(within),U=int(u.sum()),R=int(v.sum()),cross_pairs=int((tot-within)[1]),within_pairs=int(within[1]),sha256=t['val_prediction_sha256'])
 for k,w,h in [('step',y,q),('prefix',c,p)]:
  z[k]=[auc(pairs(h[w==1],h[(w==0)&i])) for i in [np.ones_like(prior),~prior,prior]]
  assert abs(z[k][0]-t['metrics'][k+'_AUROC'])<1e-7
 return z
