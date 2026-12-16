import os,json,gzip,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap
from state_model import StateModel,_NativeFilter,marginal_bce
rows=json.load(gzip.open('data.gz'))
dom=rows[0][0]
features=[];length=[];labels=[];hist=[];prev=[];tr=[];val=[]
for i,(_,split,uid,_,st) in enumerate(rows):
 u,e,v=torch.load(f'cache/{i}.pt',map_location='cpu',weights_only=True)
 assert u==uid and e.shape==v.shape==(len(st),5120)
 (tr if split=='train' else val).append(i)
 length.append(len(st));features.append(torch.stack((e,v.float()),1))
 y=np.array(st)[:,3:5];labels.extend(y)
 prev.extend([0]+y[:-1,1].tolist())
 hist.extend([0]+np.maximum.accumulate(y[:-1,1]).tolist())
x=torch.cat(features).cuda()
del features
offset=np.cumsum([0]+length)
before=x[:,1].roll(1,0);before[offset[:-1]]=0
e=x[:,0].contiguous();v=x[:,1].contiguous();dv=v-before
target=torch.tensor(np.array(labels),device='cuda',dtype=torch.float32)
def indexes(ids):return np.concatenate([np.arange(offset[i],offset[i+1]) for i in ids])
iv=indexes(val)
gold=np.array(labels)[iv];was=np.array(prev)[iv].astype(bool);seen=np.array(hist)[iv].astype(bool)
U=was&(gold[:,0]==0);R=(~was)&seen&(gold[:,0]==0)
print('TRAINING',dom,len(tr),len(val),len(iv),int(U.sum()),int(R.sum()))
def scores(o):
 q,p,r,h=o.T
 y,c=gold.T
 out=dict(step=auc(y,q),prefix=auc(c,p),repair=auc(1-c[U],r[U]),reentry=auc(c[R],h[R]))
 for mask,k in [(~seen,'pre'),(seen,'post')]:
  m=mask|(c==1)
  out[k]=auc(c[m],p[m])
 return out
def fit(arm,z):
 torch.manual_seed(42);random.seed(42);rng=np.random.default_rng(42)
 net=StateModel(5120)
 if z.shape[1]!=5120:
  net.recovery=nn.Linear(z.shape[1],1);net.reentry=nn.Linear(z.shape[1],1)
 net=net.cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
 def pred(ids,ix):
  ee=e[ix];zz=z[ix]
  logits=torch.cat([net.step(ee),net.recovery(zz),net.reentry(zz)],1)
  return _NativeFilter.apply(logits,tuple(length[j] for j in ids))
 best=None;rank=None;start=time.time()
 for epoch in range(1,101):
  batch=[];size=0
  order=rng.permutation(tr)
  for k,j in enumerate(order):
   batch.append(j);size+=length[j]
   if size<256 and k+1<len(order):continue
   ix=torch.as_tensor(indexes(batch),device='cuda')
   opt.zero_grad(set_to_none=True)
   loss=marginal_bce(pred(batch,ix)[:,:2],*target[ix].T)
   loss.backward();opt.step();batch=[];size=0
  with torch.no_grad():
   a=pred(val,torch.as_tensor(iv,device='cuda'))
   loss=float(marginal_bce(a[:,:2],*target[iv].T));o=a.cpu().numpy()
   assert np.isfinite(o).all() and np.isfinite(loss)
   key=(sum(auc(gold[:,k],o[:,k]) for k in (0,1))/2,sum(ap(gold[:,k],o[:,k]) for k in (0,1))/2,-loss)
   if rank is None or key>rank:
    rank=key;best=dict(domain=dom,arm=arm,n=len(labels),epoch=epoch,nval=len(iv),**scores(o))
    np.save(f'val{arm}.npy',o)
    torch.save(net.state_dict(),f'best{arm}.pt')
   elif epoch-best['epoch']>=10:break
  if epoch%10==0:print(arm,epoch,round(time.time()-start,1))
 print('BEST',best)
 return best
results=[]
for arm in range(5):
 if Path(f'E{arm}.json').exists():r=json.load(open(f'E{arm}.json'))
 else:
  z=[e,v,dv][arm] if arm<3 else torch.cat((before,v) if arm==3 else (e,dv),dim=1)
  r=fit(arm,z);del z
  Path(f'E{arm}.json').write_text(json.dumps(r))
 results.append(r)
Path('results.json').write_text(json.dumps(results))
print('COMPLETE')
