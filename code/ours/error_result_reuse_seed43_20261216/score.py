from pathlib import Path
import json,hashlib,zlib,base64,numpy as np
root=Path('experiments/simple_streaming_framework_exploration/readout/error_result_reuse_seed43_20261216')
from scipy.stats import rankdata
from collections import defaultdict
report={}
def audit(mat,target,cols):
 a=np.asarray(mat,float);z=a[:,target].astype(bool);nt=int(a[:,0].max()+1)
 out=dict(n=len(a),active=int(z.sum()),recovered=int((~z).sum()),trajectories=len(set(a[:,0])))
 if not z.any() or z.all():return out
 def auc(x):
  n=z.sum();return float((rankdata(x)[z].sum()-n*(n+1)/2)/(n*(len(x)-n)))
 for name,i in cols.items():
  x=a[:,i];p=x>0
  out[name]=dict(hit_U=int(sum(p&z)),hit_R=int(sum(p&~z)),trajectories=len(set(a[p,0])),auc=auc(x))
 # Stratify by preceding state, accumulated number of erroneous steps, run age, step index and current length
 bins=defaultdict(lambda:[[],[]])
 for row in a:
  bins[tuple(row[7:12])][int(row[target])].append(row)
 groups=[(np.array(f),np.array(t)) for f,t in bins.values() if f and t]
 if groups:
  w=np.array([len(f)*len(t) for f,t in groups])
  out['matched']=dict(pairs=int(w.sum()),rows=sum(len(f)+len(t) for f,t in groups))
  for name,i in cols.items():
   hits=0
   for f,t in groups:
    v=np.sort(f[:,i])
    hits+=sum(np.searchsorted(v,t[:,i],side='left')+np.searchsorted(v,t[:,i],side='right'))*.5
   out['matched'][name]=float(hits/w.sum())
 b=np.stack([np.bincount(a[:,0].astype(int),weights=x,minlength=nt) for x in [z,~z,z*a[:,2],(~z)*a[:,2]]],1)
 rng=np.random.default_rng(43);m=b[rng.integers(nt,size=(2000,nt))].sum(1);m=m[(m[:,0]>0)&(m[:,1]>0)]
 out['oracle_difference_ci_pp']=np.percentile(100*(m[:,2]/m[:,0]-m[:,3]/m[:,1]),[2.5,97.5]).tolist()
 return out
def pred(d):
 p=root/'runtime'/'wd'/(d+'.WD.val.npz')

 a=np.load(p); ids=a['position_id'];y=a['y'].astype(int);c=a['c'].astype(int);q=a['probability'][:,0]
 order=sorted(range(len(y)),key=lambda i:(ids[i].split(':')[0],int(ids[i].split(':')[1])))
 digest=hashlib.sha256(''.join(f"{ids[i]},{y[i]},{c[i]}\n" for i in order).encode()).hexdigest()
 return digest,y[order],c[order],q[order],ids[order]
for l in (root/'runtime/matched.dat').read_text().splitlines():
 d,expected,blob=l.split()
 tr=json.loads(zlib.decompress(base64.b64decode(blob)))
 digest,y,c,q,ids=pred(d)
 assert expected==digest and len(set(ids))==len(y)==sum(map(len,tr)) and (y<=c).all() and np.isfinite(q).all() and q.min()>=0 and q.max()<=1
 rows=[];off=0
 for g,t in enumerate(tr):
  end=off+len(t)
  assert len(set(i.split(':')[0] for i in ids[off:end]))==1
  past=run=0;prev=0
  for j,(length,outputs,inputs,links,neg,broad) in enumerate(t):
   i=off+j; assert all(0<=k<j for k in links+neg)
   if past and not y[i]:
    wrong=any(y[off+k] for k in links)
    wd=max([q[off+k] for k in links],default=0.)
    rejected=any(y[off+k] for k in neg)
    assert all(0<=k<j for k in broad)
    rows.append([g,c[i],wrong,wd,bool(links),rejected,j,prev,past.bit_length(),run.bit_length(),j.bit_length(),length.bit_length(),any(y[off+k] for k in broad),max([q[off+k] for k in broad],default=0.),bool(broad)])
   past+=int(c[i]);run=run+1 if c[i]==prev else 1;prev=c[i]
  off=end
 stats=dict(all_steps=len(y),trajectories=len(tr),matched_steps=sum(bool(i[3]) for t in tr for i in t),digest=digest)
 for name,a in [('all',rows),('prev_U',[r for r in rows if r[7]]),('prev_R',[r for r in rows if not r[7]]),('linked',[r for r in rows if r[4]])]:
  if a:stats[name]=audit(a,1,{'oracle':2,'wd':3,'control':4,'denied':5,'broad':12,'broad_wd':13,'broad_control':14})
 report[d]=stats
 for k in ['all','prev_U','prev_R','linked']:
  b=stats.get(k,{})
  if 'oracle' not in b:continue
  print(d,k,b['active'],b['recovered'],b['oracle']['hit_U'],b['oracle']['hit_R'],*(round(100*b[x]['auc'],2) for x in ['oracle','wd','control']),round(100*b.get('matched',{}).get('oracle',0),2),np.round(b['oracle_difference_ci_pp'],2))
(root/'result').mkdir(exist_ok=True)
(root/'result/index.json').write_text(json.dumps(report,indent=2)+'\n')
