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
 gj=torch.as_tensor(groups[j],device='cuda')
 # Select endpoints of recovery or re-entry pairs only on the fit partition.
 hist=np.concatenate([np.maximum.accumulate(np.r_[0,c[i][v][:-1]]) for v in np.split(np.arange(len(i)),np.flatnonzero(np.diff(groups[i]))+1)])
 hist=torch.as_tensor(hist,device='cuda').bool()
 for label,t,mask in [('Step',yy,torch.ones_like(hist)),('Carry',cc,hist & (yy==0))]:
  for span in [1,4]:
   keep=(gr[span:]==gr[:-span]) & mask[span:] & mask[:-span]
   right=torch.where(keep)[0]+span
   left=right-span
   delta=t[right]-t[left]
   # Balance stable pairs and flips without conditioning on held-out labels.
   flip=delta!=0
   assert flip.sum()>5 and (~flip).sum()>5
   weight=torch.where(flip,0.5/flip.float().mean(),0.5/(~flip).float().mean()).sqrt()
   X=(tr[right]-tr[left])*weight[:,None]
   gram=X.T@X
   rhs=X.T@(delta*weight)
   gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-5))
   beta=torch.linalg.solve(gram.double(),rhs.double()).float()
   scale=(tr@beta).std().clamp_min(1e-6)
   val=(va@beta)/scale
   change=val-val.roll(span)
   change[:span]=0
   change[span:]*=(gj[span:]==gj[:-span])
   assert torch.isfinite(change).all()
   v=change.cpu().numpy()
   out['Pulse'+str(span)+label]=v.clip(-3,3)
   z=v.copy()
   for k in range(1,len(z)):
    if groups[j[k]]==groups[j[k-1]]:z[k]+=.8*z[k-1]
   out['Trace'+str(span)+label]=(z/span).clip(-3,3)
   del X,gram
 return out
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
 write(home/'SCREEN.json',dict(domain=d,source=m.sha(HERE/'proto.py'),train=avg,splits=results,good=good,test=False))
run()
