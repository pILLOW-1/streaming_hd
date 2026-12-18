import sys
from pathlib import Path
r=Path(sys.argv[1])
import numpy as np,json
from pathlib import Path
def auc(y,v):
 y=y.astype(bool)
 order=np.argsort(v)
 _,i,c=np.unique(v[order],return_inverse=True,return_counts=True)
 rank=(np.cumsum(c)-(c-1)/2)[i]
 n=int(y.sum())
 return float((rank[y[order]].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def compare(d):
 a=np.load(r/d/'FirstPeakRank/test.npz')
 b=np.load(r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2/test.npz')
 for name in ['position_id','y','c']:assert np.array_equal(a[name],b[name])
 y=a['y'].ravel();c=a['c'].ravel()
 g=np.array([str(v).rsplit(':',1)[0] for v in a['position_id']])
 start=np.maximum.accumulate(np.where(np.r_[True,g[1:]!=g[:-1]],np.arange(len(g)),0))
 h=c.astype(int).cumsum()-c.astype(int)
 before=h==h[start]
 out={}
 for name,step,prefix in [('WD',b['probability'][:,0],b['probability'][:,:2].sum(1)),('peak',a['probability'][:,0],a['probability'][:,:2].sum(1))]:
  positive=np.flatnonzero(before & (c==1) & (start<np.arange(len(c))))
  peak=np.asarray([step[start[i]:i].max() for i in positive])
  mass=np.asarray([1.-np.prod(1.-step[start[i]:i]) for i in positive])
  root=r if name=='peak' else r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'
  f=root/d/('FirstPeakRank' if name=='peak' else 'CurrentStepFilterWD1e2')/'INDEPENDENT_ACCEPTANCE.json'
  cut=json.loads(f.read_text())['metrics']['step']['threshold'] if name=='peak' else {'Logic': 0.08816370368003845, 'Factuality': 0.22448481619358063, 'Science': 0.10734927654266357}[d]
  out[name]=dict(n=len(positive),win=float((step[positive]>peak).mean()),max_prior_q=float(peak.mean()),prior_mass=float(mass.mean()),recall=float((step[positive]>=cut).mean()),any_pre_alarm=float((peak>=cut).mean()),threshold=cut,first_is_step_positive=int(y[positive].sum()),first_vs_clean=auc(c[before],step[before]))
 return out
print(json.dumps({d:compare(d) for d in ['Logic','Factuality','Science']}))
