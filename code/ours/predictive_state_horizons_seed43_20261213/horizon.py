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
def idxs(t):
 lens=[len(r['retained_original_step_ids'])for r in t.records]
 return np.split(np.arange(len(t.y)),np.cumsum(lens)[:-1]),lens
def score(x,ys,cs,i,j,lengths):
 # Complete retained trajectories in both i and j.
 train=np.zeros(len(x),bool);train[i]=True
 seq=np.repeat(np.arange(len(lengths)),lengths)
 assert not np.any(train[j])
 assert np.all((train[1:]==train[:-1])|(seq[1:]!=seq[:-1]))
 ii=torch.as_tensor(i,device='cuda')
 jj=torch.as_tensor(j,device='cuda')
 X=x[ii]
 sd,mean=torch.std_mean(X,0);sd=sd.clamp_min(1e-4)
 X.sub_(mean).div_(sd).clamp_(-5,5)
 center=X.mean(0);X-=center
 cov=(X.T@X)/len(i)
 targets=np.zeros((len(i),6,3),np.float32)
 horizons=[0,1,2,4,8,16]
 for a,h in enumerate(horizons):
  k=i+h;valid=seq[i]==seq[k.clip(max=len(seq)-1)]
  valid&=k<len(seq);t=k[valid]
  assert train[t].all()
  y,c=ys[t].astype(float),cs[t].astype(float)
  goals=np.stack([y,c*(1-y),1-c],axis=1)
  # Censored rows have zero centered target, using a shared covariance.
  targets[valid,a]=(goals-goals.mean(0))
 rhs=X.T@torch.tensor(targets.reshape(len(i),-1),device='cuda')/len(i)
 del X
 coef=[]
 for reg in regs:
  C=cov.double();C.diagonal().add_(reg*cov.diag().mean())
  coef.append(torch.cholesky_solve(rhs.double(),torch.linalg.cholesky(C)).float())
 W=torch.cat(coef,dim=1)
 norm=(W*(cov@W)).sum(0).clamp_min(1e-10).sqrt()
 pred=(((x[jj]-mean)/sd).clamp(-5,5)-center)@W/norm
 pred=pred.view(len(j),3,6,3).cpu().numpy()
 prev=np.zeros_like(pred[:,:,0]);pooled=np.zeros_like(prev);count=np.zeros(len(j))
 for a,h in enumerate(horizons[1:],1):
  legal=(seq[j[h:]]==seq[j[:-h]])&(j[h:]-j[:-h]==h)
  dst=np.where(legal)[0]+h
  pooled[dst]+=pred[dst-h,:,a];count[dst]+=1
  if h==1:prev[dst]=pred[dst-h,:,a]
 pooled/=count.clip(min=1)[:,None,None]
 return {'H1':prev,'H2':pooled,'H3':.5*(pred[:,:,0]+pooled)}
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
 if d=='Science':
  bfile=ROOT.parent/cfg['prior_score']/'Science.T2.val.npz'
  kfile=ROOT.parent/cfg['prior_ridge']/d/'val.npz'
  with np.load(bfile) as f, np.load(kfile) as g:
   assert np.array_equal(g['position_id'],v.keys)
   tq,tp=f['q'],f['p'];kq=g['q']
  # Both saved in original validation split order. Check the temporal score against its receipt.
  valpath=ROOT.parent/cfg['base']/d/w.ARM/f'layer_{l:02d}'/'val.npz'
  assert m.sha(valpath)==cfg['pins'][d]['val_prediction_sha256']
  with np.load(valpath) as f:
   assert np.array_equal(f['position_id'],v.keys)
   q=f['probability'][:,0];p=f['probability'][:,:2].sum(1)
  y,c=v.y.astype(bool),v.c.astype(bool)
  vi,_=idxs(v)
  assert np.allclose(metrics(tq,tp,y,c,vi),m.rd(bfile.parent/'Science.json')['val']['2'])
  b=np.divide(tp-tq,1-tq,out=np.zeros_like(tp),where=tq<1).clip(0,1)
  result['composition']={tag:metrics(s,s+(1-s)*b,y,c,vi) for tag,s in [('locked_step',q),('ridge_step',kq)]}
  result['composition']['base']=metrics(q,p,y,c,vi)
  print('Science composition',result['composition'],flush=True)
 write(dest/'SCREEN.json',result)
run()

