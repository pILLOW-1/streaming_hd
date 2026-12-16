from pathlib import Path
import json,hashlib,zlib,base64,numpy as np
root=Path('experiments/simple_streaming_framework_exploration/readout/error_result_reuse_seed43_20261216')
from sklearn.metrics import roc_auc_score
stats=json.loads((root/'result/index.json').read_text())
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
 assert digest==expected and len(ids)==len(set(ids)) and len(y)==stats[d]['all_steps']
 assert np.all((q>=0)&(q<=1)) and set(y)==set(c)=={0,1}
 begin=0;rows=[]
 for t in tr:
  end=begin+len(t);Y=y[begin:end];C=c[begin:end];Q=q[begin:end]
  for j in np.where((Y==0)&((np.cumsum(C)-C)>0))[0]:
   L=t[j][3];B=t[j][5]
   rows.append([C[j],C[j-1],int(bool(L)),max(Y[L],default=0),max(Q[L],default=0),int(bool(B)),max(Y[B],default=0),max(Q[B],default=0)])
  begin=end
 m=np.array(rows)
 for key,mask in [('all',m[:,0]>=0),('prev_U',m[:,1]==1),('prev_R',m[:,1]==0),('linked',m[:,2]==1)]:
  z=m[mask]
  if not len(z):continue
  r=stats[d][key];assert len(z)==r['n'] and z[:,0].sum()==r['active']
  for i,name in enumerate(['control','oracle','wd','broad_control','broad','broad_wd'],2):
   assert abs(roc_auc_score(z[:,0],z[:,i])-r[name]['auc'])<1e-10
 print(d,'verified')
