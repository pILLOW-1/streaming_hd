import numpy as np,json,gzip
from pathlib import Path
from scipy.stats import rankdata
def auc(y,z):
 n=y.sum();m=len(y)-n
 assert n*m>0
 return float((rankdata(z)[y==1].sum()-n*(n+1)/2)/(n*m))
rows=json.load(gzip.open('data.gz'))
uid=set();labels=[];prior=[];earlier=[];adj=[];ids=[]
for i,(dom,split,key,_,steps) in enumerate(rows):
 assert key not in uid and Path(f'cache/{i}.pt').exists()
 uid.add(key)
 if split=='train':continue
 assert split=='val'
 prev=0;seen=False;last=-2
 for j,a,b,y,p in steps:
  assert j>last and b>a and 0<=y<=p<=1
  labels.append([y,p]);prior.append(prev);earlier.append(seen);ids.append((key,j));adj.append(j==last+1)
  last=j;prev=p;seen=seen or bool(p)
y,c=np.array(labels).T
assert len(set(ids))==len(y)
seen=np.array(earlier);pre=np.array(prior);adj=np.array(adj)
u=(pre==1)&(y==0);r=(pre==0)&seen&(y==0)
arr=json.load(open('results.json'))
assert len(arr)==5
for k,rec in enumerate(arr):
 o=np.load(f'val{k}.npy')
 assert o.shape==(len(y),4) and np.isfinite(o).all() and (o>=0).all() and (o<=1.000001).all()
 q,p,rho,eta=o.T
 assert (q<=p+1e-6).all()
 for key,label,score,sel in [('step',y,q,y>=0),('prefix',c,p,c>=0),('pre',c,p,(c==1)|~seen),('post',c,p,(c==1)|seen),('repair',1-c,rho,u),('reentry',c,eta,r)]:
  assert abs(auc(label[sel],score[sel])-rec[key])<1e-8
 rec.update(repair_adj=auc(1-c[u&adj],rho[u&adj]),reentry_adj=auc(c[r&adj],eta[r&adj]),U=int(sum(u&adj)),R=int(sum(r&adj)),repair_count=int((1-c[u&adj]).sum()),reentry_count=int(c[r&adj].sum()))
 assert rec['nval']==len(y) and rec['arm']==k
Path('verified.json').write_text(json.dumps(arr))
print('Verified',dom,len(y))
