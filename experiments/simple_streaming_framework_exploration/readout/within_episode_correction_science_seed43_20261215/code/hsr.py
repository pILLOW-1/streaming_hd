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
domain=sys.argv[1]
out=root/domain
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

def candidates(d):
 j=d['j'];j=j[(d['c'][j-1]==1)&(d['y'][j]==0)]
 age=d['a'][j-1,0];s=j-age
 assert (age>0).all()
 tid=np.cumsum(d['pos']==0)
 p=j[d['c'][j]==0];n=j[d['c'][j]==1]
 onset=np.full(len(tid),-1);onset[j]=s
 groups={}
 for i in n:groups.setdefault(onset[i],[]).append(i)
 anchors=np.array([i for i in p if onset[i] in groups])
 assert all(max(groups[onset[i]])<i for i in anchors)
 d.update(tid=tid,onset=onset,p=p,n=n,groups=groups,anchors=anchors)
def pools(d):
 n=d['n'];t=d['tid'];g=d['groups'];o=d['onset']
 by={i:n[t[n]==i] for i in np.unique(t[n])}
 other={i:n[t[n]!=i] for i in by}
 return [[other[t[i]],by[t[i]],np.array(g[o[i]])] for i in d['anchors']]
def pairs(d):
 p=d['anchors'];o=d['onset'];t=d['tid'];a=d['pos']
 lens=np.floor(np.log2(d['length'])).astype(int);pos=np.floor(np.log2(1+a)).astype(int)
 from collections import defaultdict
 ctr=defaultdict(list)
 for i in d['n']:
  age=i-o[i]
  ctr[age,pos[i],lens[i]].append(i)
 match=[];allpairs=[]
 for i in p:
  age=i-o[i];prev=d['groups'][o[i]]
  for j in prev:allpairs.append((i,j,1/len(prev)))
  # Match a real step against a continuing episode observed to the same age.
  # Compare to the latest earlier candidate at exactly the same lag.
  j=prev[-1];lag=i-j
  valid=[h for h in ctr[age,pos[i],lens[i]] if t[h]!=t[i] and o[h-lag]==o[h] and d['c'][h-lag]==1 and lens[h-lag]==lens[j]]
  for h in valid:match.append((i,j,h,h-lag,1/len(valid)))
 ix,jx,w=np.array(allpairs).T
 i,j,h,k,v=np.array(match).T
 return ix.astype(int),jx.astype(int),w,i.astype(int),j.astype(int),h.astype(int),k.astype(int),v
def win(a,b):return (a>b).astype(float)+.5*(a==b)
def summarize(s):
 ix,jx,w,i,j,h,k,v=vv
 def M(x):return 100*np.average(x,weights=v)
 p=val['p'];n=val['n']
 y=np.r_[np.ones(len(p)),np.zeros(len(n))]
 auc=100*roc_auc_score(y,s[np.r_[p,n]])
 z=np.sort(s[n]);assert abs(auc-50*(np.searchsorted(z,s[p],'left')+np.searchsorted(z,s[p],'right')).mean()/len(n))<1.e-6
 ans=dict(global_auc=auc,within=100*np.average(win(s[ix],s[jx]),weights=w),real=M(win(s[i],s[j])),control=M(win(s[h],s[k])),matched=M(win(s[i],s[h])),change=M(win(s[i]-s[j],s[h]-s[k])))
 ans['gap']=ans['real']-ans['control']
 return ans
def fit(k):
 x=train['x'];p=train['anchors']
 rng=np.random.default_rng(42)
 model=torch.nn.Linear(x.shape[1],1,bias=False,device='cuda')
 torch.nn.init.zeros_(model.weight)
 opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
 best=-1;trace=[]
 ix,jx,w,*_=vv
 for ep in range(1,31):
  assert time.time()<deadline
  neg=np.array([v[k][int(rng.random()*len(v[k]))] for v in choices])
  assert (train['c'][neg]==1).all()
  order=rng.permutation(len(p))
  for start in range(0,len(order),256):
   idx=order[start:start+256]
   dx=x[p[idx]]-x[neg[idx]]
   loss=F.softplus(-model(dx)).mean()
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  with torch.no_grad():s=model(val['x']).flatten().cpu().numpy().astype(float)
  score=100*np.average(win(s[ix],s[jx]),weights=w)
  assert np.isfinite(s).all()
  trace.append(score)
  if score>best:
   epoch=ep;best=score;saved=s.copy();m.atomic_torch(out/f'D{k+1}.pt',model.state_dict())
  if ep-epoch>=10:break
 f=out/f'D{k+1}.npz'
 np.savez_compressed(f,score=saved,position_id=val['keys'])
 with np.load(f) as arc:
  assert np.array_equal(arc['position_id'],val['keys']) and np.array_equal(arc['score'],saved)
  r=summarize(arc['score'])
 assert abs(r['within']-best)<1e-7
 r.update(epoch=epoch,trace=trace,sha=m.sha(f))
 print(k,r,flush=True)
 return r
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
  rho=data['rho'].astype(float).reshape(-1)
 candidates(train);candidates(val);choices=pools(train);vv=pairs(val)
 assert len(val['anchors'])==1253 and len(val['p'])==2897
 ref=summarize(rho);assert abs(ref['within']-54.22)<.01
 res=dict(domain=domain,n_train=len(train['anchors']),n_episodes=len(val['anchors']),n_pairs=len(vv[0]),matched_episodes=len(np.unique(vv[3])),matched_pairs=len(vv[3]),matched_trajectories=len(np.unique(val['tid'][vv[3]])),results={'WD':ref})
 print('READY',res,flush=True)
 for k in range(3):
  res['results'][f'D{k+1}']=fit(k);write(out/'partial.json',res)
 write(out/'result.json',res)
