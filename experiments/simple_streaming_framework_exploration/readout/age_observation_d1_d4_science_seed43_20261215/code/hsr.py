import os,sys,json,time,hashlib
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from feature_inputs import Inputs,m,HERE
root=HERE.parent
out=root/'Science'
out.mkdir(exist_ok=True)
deadline=m.rd(root/'BUDGET.json')['deadline']-35
def write(p,obj):
 tmp=p.with_suffix('.pending')
 tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(p)
def prepare(part):
 data=inputs.data[part];feat=torch.cat(inputs.rows[part]);ids=[];ages=[];z=[];pos=[];length=[]
 for row in data.records:
  a=r=0
  for i,(j,c) in enumerate(zip(row['retained_original_step_ids'],row['prefix_hallucination'])):
   ids.append(str(row['sample_id'])+':'+str(j))
   l,h=row['all_spans'][j];length.append(max(1,h-l));pos.append(i)
   if c:a+=1;r=0
   else:r=r+1 if a or r else 0;a=0
   z.append((1 if a==1 else 2) if a else (3 if r==1 else 4) if r else 0)
   ages.append([a,r])
 z=np.array(z);ages=np.array(ages)
 assert np.array_equal(ids,data.keys) and len(ids)==len(set(ids))==len(feat)
 assert np.array_equal(ages[:,0]>0,data.c)
 j=np.flatnonzero(np.array(pos)>0)
 assert np.array_equal(np.array(pos)[j]-1,np.array(pos)[j-1])
 return dict(x=feat,z=z,a=ages,j=j,pos=np.array(pos),length=np.array(length),keys=np.array(ids),c=np.array(data.c),y=np.array(data.y))
def design(d,k):
 j=d['j']; x=d['x']
 if k=='D2':x=x[j]
 if k=='D3':x=torch.cat((x[j-1],x[j]),1)
 y=np.log1p(d['a']).astype('f') if k=='D4' else d['z'][j-1] if k in ('D2','D3') else d['z']
 return x,torch.as_tensor(y,device='cuda')
def rank(y,s):
 y=np.asarray(y,bool);v=np.sort(s[y]);b=s[~y]
 n=len(v)*len(b)
 return n-(np.searchsorted(v,b,'left')+np.searchsorted(v,b,'right')).sum()*.5,n
def assess(y,s,g):
 u,n=rank(y,s);a=100*u/n
 assert abs(a-100*roc_auc_score(y,s))<1e-7
 ret=[a]
 for bins in g:
  order=np.argsort(bins);chunks=np.split(order,np.flatnonzero(np.diff(bins[order]))+1)
  h,c=map(sum,zip(*(rank(y[ix],s[ix]) for ix in chunks)))
  ret.append(100*h/c if c else None)
 return ret
def metrics(k,s,d):
 j=d['j'];z=d['z'][j-1];u=(z==1)|(z==2);r=z>=3
 if k=='D4':
  a,b=s.T;state=a-b;fresh=-a;repair=-b
 else:
  _,a,b,c,h=s.T
  state=a+b-c-h
  fresh=a/np.maximum(a+b,1.e-30);repair=c/np.maximum(c+h,1.e-30)
 g=d['pos'][j]*1024+np.floor(np.log2(d['length'][j])).astype(int)*32+np.floor(np.log2(d['length'][j-1])).astype(int)
 groups=[g,g*10+wd_bin]
 def acc(mask,y,v):
  return assess(y[mask],v[mask],[b[mask] for b in groups])
 mu=u&(d['y'][j]==0);mr=r&(d['y'][j]==0)
 return dict(state=acc(u|r,u,state),freshU=acc(u,z==1,fresh),freshR=acc(r,z==3,repair),
   correction=acc(mu,d['c'][j]==0,fresh),reentry=acc(mr,d['c'][j]==1,repair),
   n=len(j),nU=int(mu.sum()),nR=int(mr.sum()))
def fit(k):
 x,y=design(train,k);v,t=design(val,k)
 torch.manual_seed(42);rng=np.random.default_rng(42)
 net=torch.nn.Linear(x.shape[1],2 if k=='D4' else 5,device='cuda')
 torch.nn.init.zeros_(net.weight);torch.nn.init.zeros_(net.bias)
 opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
 loss=F.mse_loss if k=='D4' else F.cross_entropy
 best=1e30;trace=[]
 for ep in range(1,51):
  assert time.time()<deadline
  order=torch.tensor(rng.permutation(len(x)),device='cuda')
  total=torch.zeros((),device='cuda')
  for ix in order.split(512):
   opt.zero_grad(set_to_none=True);l=loss(net(x[ix]),y[ix]);l.backward();opt.step();total+=l.detach()*len(ix)
  with torch.no_grad():
   a=net(v);vl=loss(a,t).item()
   trace.append([float(total/len(x)),vl]);assert np.isfinite(trace[-1]).all()
   if vl<best:
    best=vl;epoch=ep
    score=(a if k=='D4' else a.softmax(1)).cpu().numpy().copy()
    m.atomic_torch(out/(k+'.pt'),net.state_dict())
  if ep-epoch>=10:break
 j=val['j'];idx=j-1 if k in ['D1','D4'] else j
 if k in ['D1','D4']:score=score[idx]
 f=out/(k+'.npz');np.savez_compressed(f,score=score,position_id=val['keys'][j],target_id=val['keys'][j-1])
 with np.load(f) as arc:
  assert np.array_equal(arc['position_id'],val['keys'][j]) and np.array_equal(arc['target_id'],val['keys'][j-1]) and np.array_equal(arc['score'],score)
  res=metrics(k,arc['score'],val)
 res.update(epoch=epoch,epochs=len(trace),loss=best,sha=m.sha(f),ntrain=len(x))
 write(out/(k+'.curve.json'),trace)
 print(k,res,flush=True)
 return res
if __name__=='__main__':
 assert sys.argv[1]=='Science'
 m.setup()
 inputs=Inputs('Science',47,['train','val'])
 assert not set(inputs.data['train'].group)&set(inputs.data['val'].group)
 train=prepare('train');val=prepare('val')
 assert len(val['keys'])==39445
 j=val['j']
 wd=root.parent/'error_state_filter_current_step_wd1e2_seed43_20261209/Science/CurrentStepFilterWD1e2/layer_47/val.npz'
 assert m.sha(wd)=='b9b466b6a014d9b83270a4e395e2c7f6bf5d784417a4abcc57459dfd64b9cc45'
 with np.load(wd) as data:
  assert all(np.array_equal(data[key],val[name]) for key,name in [('position_id','keys'),('y','y'),('c','c')])
  p=data['probability'][:,:2].sum(1)[j-1]
 wd_bin=np.minimum(9,(10*p).astype(int))
 z=val['z'][j-1];sel=z>0
 res=dict(domain='Science',wd_state=100*roc_auc_score(z[sel]<3,p[sel]),counts=np.bincount(z).tolist(),results={})
 for k in ['D1','D2','D3','D4']:
  res['results'][k]=fit(k);write(out/'partial.json',res)
 write(out/'result.json',res)
