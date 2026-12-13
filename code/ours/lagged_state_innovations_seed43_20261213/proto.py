import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from revision import matrix,metrics,revise,logit
from sklearn.metrics import roc_auc_score
cfg=m.rd(HERE/'config.json')
d=['Science','Logic','Factuality'][int(sys.argv[1])]
home=ROOT/d;home.mkdir(exist_ok=True,parents=True)
owner=(home/'owner').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
pin=cfg['pins'][d];layer=pin['layer']
def meta(t):
 L=[len(r['retained_original_step_ids']) for r in t.records]
 return L,np.split(np.arange(len(t.y)),np.cumsum(L)[:-1])
from scipy.special import expit,logit
m.setup()
torch.backends.cuda.matmul.allow_tf32=True
from scipy.special import expit,logit
def solve(x,t,group,mode):
 if mode in ['Within','Balanced','Energy']:
  count=group.bincount().float().clamp_min(1)
  def center(a):
   mean=a.new_zeros((len(count),a.shape[1])).index_add_(0,group,a)/count[:,None]
   return a-mean[group]
  x=center(x);t=center(t)
  if mode=='Balanced':
   scale=(count.mean()/count[group]).sqrt()[:,None]
   x*=scale;t*=scale
 elif mode=='Change':
  keep=group[1:]==group[:-1]
  x=(x[1:]-x[:-1])[keep];t=(t[1:]-t[:-1])[keep]
 else:
  x=x-x.mean(0);t=t-t.mean(0)
 gram=x.T@x
 rhs=x.T@t
 gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-5))
 return torch.linalg.solve(gram.double(),rhs.double()).float()
def train_scores(x,y,c,groups,i,j):
 it=torch.as_tensor(i,device='cuda');iv=torch.as_tensor(j,device='cuda')
 tr=x[it];sd,mu=torch.std_mean(tr,0);sd.clamp_min_(1e-5)
 tr.sub_(mu).div_(sd).clamp_(-5,5)
 va=(x[iv]-mu).div_(sd).clamp_(-5,5)
 yy=torch.as_tensor(y[i],dtype=torch.float32,device='cuda')
 cc=torch.as_tensor(c[i],dtype=torch.float32,device='cuda')
 gr=torch.as_tensor(groups[i],device='cuda')
 out={}
 for lag in [1,4,16]:
  gj=torch.as_tensor(groups[j],device='cuda')
  shifted=tr.roll(lag,0);sv=va.roll(lag,0)
  full=gr==gr.roll(lag);valid=gj==gj.roll(lag)
  full[:lag]=False;valid[:lag]=False
  for label,target,mask in [('Step',yy,full),('Carry',cc,full&(yy==0))]:
   # One covariance, two supervised directions. Lag labels enter the second target only.
   pair=torch.stack([target,target-target.roll(lag)],dim=1)
   dx=tr[mask]-shifted[mask]
   beta=solve(dx,pair[mask],gr[mask],'Global')
   ref=dx@beta
   v=(((va-sv)@beta-ref.mean(0))/ref.std(0).clamp_min(1e-6)).clamp(-4,4)
   v[~valid]=0
   for z,kind in enumerate(['Level','Delta']):
    out[kind+str(lag)+label]=v[:,z].cpu().numpy()
   del dx
  del shifted,sv
 return out
def old_validation(x,t,g):
 v=Inputs(d,layer,['val']);data=v.data['val']
 assert not set(t.group)&set(data.group)
 f=ROOT.parent/cfg['base']/d/w.ARM/f'layer_{layer:02d}'/'val.npz'
 assert m.sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  assert all(np.array_equal(z[k],a) for k,a in [('position_id',data.keys),('y',data.y),('c',data.c)])
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
 va=torch.cat(v.rows['val']).cuda()
 sd,mu=torch.std_mean(x,0);sd.clamp_min_(1e-5)
 tr=((x-mu)/sd).clamp_(-5,5);va.sub_(mu).div_(sd).clamp_(-5,5)
 yy=torch.tensor(t.y,dtype=torch.float32,device='cuda');cc=torch.tensor(t.c,dtype=torch.float32,device='cuda')
 gr=torch.tensor(g,device='cuda');scores={}
 for mode in ['Within','Balanced']:
  for label,target,mask in [('Step',yy,yy>=0),('Carry',cc,yy==0)]:
   beta=solve(tr[mask],target[mask,None],gr[mask],mode)
   ref=(tr[mask]@beta).flatten()
   scores[mode+label]=(((va@beta).flatten()-ref.mean())/ref.std().clamp_min(1e-6)).clamp(-4,4).cpu().numpy()
 J=meta(data)[1]
 return assess(scores,q,p,data.y.astype(bool),data.c.astype(bool),J)
def assess(scores,q,p,y,c,J):
 k=np.divide(p-q,1-q,out=np.zeros_like(q),where=q<1).clip(0,1)
 ref=np.array(metrics(q,p,y,c,J))
 deltas={}
 for key,v in scores.items():
  u=q;h=k
  if key.endswith('Step'):u=expit(logit(q)+.6*v)
  else:h=expit(logit(k)+.35*v)
  b=u+(1-u)*h
  a=metrics(u,b,y,c,J)
  assert abs(a[3]-100*roc_auc_score(c,b))<1e-6
  deltas[key]=(np.array(a)-ref).tolist()
 return deltas
def run():
 inp=Inputs(d,layer,['train'])
 t=inp.data['train'];x=torch.cat(inp.rows['train']).cuda();del inp
 L,I=meta(t)
 fam={r['sample_id']:r['question_family_id'] for r in m.rd(HERE/'SPLIT.json')['domains'][d]['records'] if r['split']=='train'}
 groups=np.array([fam[r['sample_id']] for r in t.records])
 assert len(set(groups))==len(groups)
 g=np.repeat(np.arange(len(L)),L)
 results=[]
 for seed in cfg['seeds']:
  perm=np.random.default_rng(seed).permutation(sorted(set(groups)))
  fit,_,hold=np.split(perm,[int(.6*len(perm)),int(.8*len(perm))])
  i=np.flatnonzero(np.isin(groups,fit)[g]);j=np.flatnonzero(np.isin(groups,hold)[g])
  with np.load(ROOT.parent/cfg['audit']/(d+str(seed)+'base.audit.npz')) as f:
   assert np.array_equal(t.keys[j],f['position_id']) and np.array_equal(t.y[j],f['y']) and np.array_equal(t.c[j],f['c'])
   q=f['q'].astype(float);p=f['p'].astype(float);y=f['y'].astype(bool);c=f['c'].astype(bool)
  J=np.split(np.arange(len(j)),np.cumsum(np.array(L)[np.isin(groups,hold)])[:-1])
  scores=train_scores(x,t.y,t.c,g,i,j)
  res=assess(scores,q,p,y,c,J)
  results.append(res);write(home/f'{seed}.json',res)
  print('split',seed,torch.cuda.max_memory_allocated(),flush=True)
 avg={key:np.mean([f[key] for f in results],0).tolist() for key in results[0]}
 good=[]
 for key,r in avg.items():
  if key.endswith('Step'):
   if r[0]>=.30 and min(f[key][0] for f in results)>0 and r[2]>0:good.append(key)
  elif r[3]>0 and r[4]>=-.2 and min(r[5:])>=.5 and min(f[key][5] for f in results)>0:good.append(key)
 write(home/'SCREEN.json',dict(domain=d,source=m.sha(HERE/'proto.py'),prior_validation=old_validation(x,t,g) if d=='Logic' else {},train=avg,splits=results,good=good,test=False))
run()
