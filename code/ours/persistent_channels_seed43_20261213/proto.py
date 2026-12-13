import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from revision import metrics
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
cfg=m.rd(HERE/'config.json')
d=['Science','Logic','Factuality'][int(sys.argv[1])]
dest=ROOT/d;dest.mkdir(exist_ok=True,parents=True)
lock=(dest/'lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
m.setup()
torch.backends.cuda.matmul.allow_tf32=True
regs=[.1,1.,10.]
alphas=[.1,.3,.6]
def smooth(x,lengths,L):
 a=torch.empty_like(x);offset=0
 for n in lengths:
  t=torch.arange(n,device=x.device)
  h=(t[:,None]-t).float()
  weight=torch.softmax((-h/L).masked_fill(h<0,-torch.inf),dim=1)
  a[offset:offset+n]=weight@x[offset:offset+n]
  offset+=n
 assert offset==len(x)
 return a
def ridge(z,y,c,i,j):
 # Sample-balanced covariance. Joint moment matrix, independent targets and coefficients.
 X=z[i];mu=X.mean(0);X-=mu
 target=torch.stack([y[i],c[i]*(1-y[i]),(1-c[i])],1)
 mean=target.mean(0);target-=mean
 cov=(X.T@X)/len(i);rhs=X.T@target/len(i)
 scale=cov.diag().mean()
 mat=cov.double()
 del cov,X
 coefs=[]
 for reg in regs:
  C=mat.clone();C.diagonal().add_(reg*scale)
  coefs.append(torch.cholesky_solve(rhs.double(),torch.linalg.cholesky(C)).float())
  del C
 W=torch.stack(coefs,dim=1).flatten(1)
 # Use TRAIN mean and SD of scores, never eval statistics.
 std=(W*(mat.float()@W)).sum(0).clamp_min(1e-10).sqrt()
 pr=(z[j]@W-mu@W)/std
 return pr.reshape(len(j),len(regs),3).cpu().numpy()
def score(x,ys,cs,i,j,lengths):
 i=torch.as_tensor(i,device='cuda');j=torch.as_tensor(j,device='cuda')
 y=torch.as_tensor(ys,device='cuda',dtype=torch.float32)
 c=torch.as_tensor(cs,device='cuda',dtype=torch.float32)
 sd,mean=torch.std_mean(x[i],0)
 z=(x-mean).div_(sd.clamp_min(1e-4)).clamp_(-5,5)
 feat={}
 feat['K1']=ridge(z,y,c,i,j)
 for key in ['K2','K3']:
  if key=='K3':z.square_()
  tot=0
  for L in [4,32]:
   v=smooth(z,lengths,L)
   tot+=ridge(v,y,c,i,j)
   del v
  feat[key]=tot*.5
 return feat
def idxs(t):
 lens=[len(r['retained_original_step_ids'])for r in t.records]
 return np.split(np.arange(len(t.y)),np.cumsum(lens)[:-1]),lens
def update(q,p,feat,key,j,a,k=0):
 z=feat[key][:,j]
 if k==0:return expit(logit(q)+a*z[:,0])
 b=np.divide(p-q,1-q,out=np.zeros_like(q),where=q<1).clip(0,1)
 return expit(logit(b)+a*(z[:,1]-z[:,2])*.5)
def measure(E,q,p,y,c,I):
 baseline=np.array(metrics(q,p,y,c,I))
 out={}
 for key in E:
  for j in range(len(regs)):
   for a in alphas:
    u=update(q,p,E,key,j,a)
    b=update(q,p,E,key,j,a,1)
    v=q+(1-q)*b
    out[f'{key}_{j}_{a}']=(np.array(metrics(u,v,y,c,I))-baseline).tolist()
 return out
def run():
 l=cfg['layers'][d]
 inp=Inputs(d,l,['train','val']);t=inp.data['train'];v=inp.data['val']
 assert not set(t.group)&set(v.group)
 x=torch.cat(inp.rows['train']).cuda();I,lens=idxs(t)
 fam={z['sample_id']:z['question_family_id'] for z in m.rd(HERE/'SPLIT.json')['domains'][d]['records'] if z['split']=='train'}
 groups=np.array([fam[z['sample_id']] for z in t.records])
 assert len(set(groups))==len(groups)
 trials=[]
 for seed in cfg['seeds']:
  order=np.random.default_rng(seed).permutation(sorted(set(groups)))
  fit,_,test=np.split(order,[int(.6*len(order)),int(.8*len(order))])
  i=np.concatenate([I[k] for k in np.where(np.isin(groups,fit))[0]])
  j=np.concatenate([I[k] for k in np.where(np.isin(groups,test))[0]])
  with np.load(ROOT.parent/cfg['audit']/(d+str(seed)+'base.audit.npz')) as f:
   assert np.array_equal(t.keys[j],f['position_id']) and np.array_equal(t.y[j],f['y']) and np.array_equal(t.c[j],f['c'])
   q=f['q'].astype(float);p=f['p'].astype(float);y=f['y'].astype(bool);c=f['c'].astype(bool)
  idx=np.split(np.arange(len(j)),np.cumsum(np.array(lens)[np.isin(groups,test)])[:-1])
  E=score(x,t.y,t.c,i,j,lens)
  tr=measure(E,q,p,y,c,idx);trials.append(tr)
  write(dest/f'{seed}.json',tr)
  print(d,seed,'post range',min(o[5] for o in tr.values()),max(o[5] for o in tr.values()),flush=True)
 avg={key:np.mean([f[key] for f in trials],axis=0).tolist() for key in tr}
 # Two independent development choices. Penalize inconsistent gains.
 def merit(key,k):
  ds=np.array([f[key] for f in trials])
  scores=ds[:,0]+.25*ds[:,2] if k==0 else ds[:,3]+.5*ds[:,5]+.25*ds[:,6]
  return float(scores.mean()-.25*scores.std())
 chosen=[max(avg,key=lambda key:merit(key,k)) for k in [0,1]]
 win=[chosen[k] if merit(chosen[k],k)>0 else 'WD' for k in [0,1]]
 write(dest/'FROZEN_TRAIN.json',dict(mean=avg,chosen=chosen,win=win))
 print(d,'TRAIN',win,[avg[k] for k in chosen],flush=True)
 result=dict(domain=d,chosen=chosen,win=win,mean=avg,source=m.sha(HERE/'proto.py'),test='NOT_RUN')
 if win!=['WD','WD']:
  old=ROOT.parent/cfg['base']/d/w.ARM/f'layer_{l:02d}'/'val.npz'
  assert m.sha(old)==cfg['pins'][d]['val_prediction_sha256']
  with np.load(old) as f:
   assert np.array_equal(v.keys,f['position_id']) and np.array_equal(v.y,f['y']) and np.array_equal(v.c,f['c'])
   q=f['probability'][:,0];p=f['probability'][:,:2].sum(1)
  vi,vl=idxs(v)
  X=torch.cat([x,torch.cat(inp.rows['val']).cuda()])
  del x,inp
  E=score(X,np.r_[t.y,np.zeros(len(q))],np.r_[t.c,np.zeros(len(q))],np.arange(len(t.y)),len(t.y)+np.arange(len(q)),lens+vl)
  u=q;b=np.divide(p-q,1-q,out=np.zeros_like(q),where=q<1).clip(0,1)
  for k,name in enumerate(win):
   if name=='WD':continue
   key,j,a=name.split('_')
   z=update(q,p,E,key,int(j),float(a),k)
   if k==0:u=z
   else:b=z
  y,c=v.y.astype(bool),v.c.astype(bool)
  result['val']={}
  for tag,step,pref in [('WD',q,p),('events',q,q+(1-q)*b),('joint',u,u+(1-u)*b)]:
   arr=metrics(step,pref,y,c,vi)
   assert abs(arr[0]-100*roc_auc_score(y,step))<1e-6 and abs(arr[3]-100*roc_auc_score(c,pref))<1e-6
   result['val'][tag]=arr
  snap(dest/'val.npz',q=u,b=b,position_id=v.keys,y=y,c=c)
  print('VAL',result['val'],flush=True)
 write(dest/'SCREEN.json',result)
run()

