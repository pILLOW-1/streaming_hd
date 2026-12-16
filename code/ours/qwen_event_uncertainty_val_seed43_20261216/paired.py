from pathlib import Path
import sys,json,numpy as np
run=Path(sys.argv[1]);d=sys.argv[2]
s=json.loads((run/'reports'/(d+'.summary.json')).read_text())
pairs=[[],[]];tot=np.zeros((2,2),int)
for f in sorted((run/'features'/d).glob('*.npz')):
 with np.load(f) as z:
  y,c,x,sp=(z[k] for k in ['y','c','values','span'])
 mean=np.stack([x[l:r].mean(0) for l,r in sp])
 valid=np.isfinite(mean).all(1)
 for j,state in enumerate([1,0]):
  eligible=valid[1:]&valid[:-1]&(y[1:]==0)&(np.maximum.accumulate(c[:-1])==1)&(c[:-1]==state)
  events=mean[1:][eligible&(c[1:]!=state)]
  controls=mean[1:][eligible&(c[1:]==state)]
  tot[j]+=[len(events),len(controls)]
  if len(events) and len(controls):
   a=[]
   for u,v in zip(events.T,controls.T):
    v=np.sort(v)
    a.append((np.searchsorted(v,u,'left')+np.searchsorted(v,u,'right')).mean()/(2*len(v)))
   pairs[j].append(a)
out={}
for j,name in enumerate(['correction','reentry']):
 assert s[name]['n']==tot[j].tolist()
 a=np.array(pairs[j]);n=len(a)
 replicates=a[np.random.default_rng(43).integers(0,n,size=(2000,n))].mean(1)
 out[name]=dict(paired_trajectories=n,mean_auc=a.mean(0).tolist(),ci=np.percentile(replicates,[2.5,97.5],axis=0).tolist())
print(json.dumps(out))
