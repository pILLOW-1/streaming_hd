"""Frozen state filter with per-domain cross-trajectory prototypes."""
import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from torch.nn import functional as F
import hashlib, math, gc
from sklearn.metrics import roc_auc_score
cfg=m.rd(HERE/'config.json')
arms=['E1','E2','E3','E4']
def pairs(pos,neg):
 n=np.sort(neg)
 return np.array([(n.searchsorted(pos,'left')+n.searchsorted(pos,'right')).sum()/2,len(pos)*len(n)])
def auc(v):
 assert v[1]>0
 return float(v[0]/v[1])
class Meta:
 def __init__(self,data):
  self.data=data
  self.y,self.c=np.asarray(data.y).astype(int),np.asarray(data.c).astype(int)
  assert (self.y<=self.c).all()
  self.n=np.array([len(r['retained_original_step_ids']) for r in data.records])
  self.g=np.repeat(np.arange(len(self.n)),self.n)
  self.ids=np.split(np.arange(len(self.y)),self.n.cumsum()[:-1])
  self.h=np.concatenate([np.maximum.accumulate(np.r_[0,self.c[i][:-1]]) for i in self.ids]).astype(bool)
  self.z=np.where(self.y==1,1,np.where(self.c==1,2,np.where(self.h,3,0)))
  self.u=(self.z==2)&self.h
  self.r=self.z==3
  self.slices=[(i[self.u[i]],i[self.r[i]]) for i in self.ids if self.u[i].any() and self.r[i].any()]
  assert len(set(data.keys))==len(self.y)
 def compare(self,score,mask=None):
  mask=np.ones(len(self.y),bool) if mask is None else mask
  u=self.u&mask;r=self.r&mask
  total=pairs(score[u],score[r])
  within=sum((pairs(score[i],score[j]) for i,j in self.slices if mask[i[0]]),np.zeros(2))
  return dict(cross=auc(total-within),within=auc(within) if within[1] else None,pooled=auc(total),cross_pairs=int((total-within)[1]),U=int(u.sum()),R=int(r.sum()))
 def report(self,a,v,verify=False):
  assert np.isfinite(v).all()
  if a in arms[:2]:
   return self.compare(v[:,0])
  q,p=v[:,0],v[:,1]
  assert np.all((q>=0)&(p<=1.000001)&(p+1e-6>=q))
  result=self.compare(p)
  for name,t,s in [('step',self.y,q),('prefix',self.c,p)]:
   result[name]=[]
   for h in [np.ones_like(self.h),~self.h,self.h]:
    neg=(t==0)&h
    val=auc(pairs(s[t==1],s[neg]))
    if verify:
     ix=(t==1)|neg
     assert abs(val-roc_auc_score(t[ix],s[ix]))<1e-10
    result[name].append(val)
  return result
def feature(rows):
 # First step has a zero previous vector and a zero previous mean.
 out=torch.empty((sum(map(len,rows)),15360),device='cuda')
 offset=0
 for row in rows:
  x=row.cuda();prev=F.pad(x[:-1],(0,0,1,0))
  avg=prev.cumsum(0)/torch.arange(len(x),device=x.device).clamp_min(1)[:,None]
  out[offset:offset+len(x)]=torch.cat((x,x-avg,x-prev),1)
  offset+=len(x)
 return out
class Net(torch.nn.Module):
 def __init__(self,a):
  super().__init__()
  self.a=a
  self.P=torch.nn.Linear(5120 if a=='E1' else 15360,64,bias=False)
  self.v=torch.nn.Parameter(torch.randn(4 if a=='E4' else 2,8,64)/8)
  self.gates=torch.nn.Parameter(torch.zeros(2))
 def forward(self,x,base):
  z=F.normalize(self.P(x[:,:self.P.in_features]),dim=1)
  sim=(z@F.normalize(self.v,dim=2).flatten(0,1).T).view(len(x),-1,8)
  s=.1*(torch.logsumexp(sim/.1,dim=2)-math.log(8))
  diff=s[:,-2]-s[:,-1]
  if self.a in arms[:2]:return diff[:,None],s
  q,k=base.unbind(1)
  def shift(x,delta):
   # exact endpoints and identity at zero
   exp=delta.clamp(-30,30).exp()
   return x*exp/((1-x)+x*exp)
  if self.a=='E4':q=shift(q,self.gates[1]*(s[:,1]-s[:,[0,2,3]].mean(1)))
  p=q.detach()+(1-q.detach())*shift(k,self.gates[0]*diff)
  return torch.stack([q,p],1),s
def gate():
 torch.manual_seed(43)
 x=torch.randn(6,5120);z=feature([x[:4],x[4:]])
 assert torch.allclose(z[3,5120:10240].cpu(),x[3]-x[:3].mean(0),atol=1e-6)
 assert torch.equal(z[4,:5120],z[4,10240:])
 base=torch.rand(6,2,device='cuda');base[0,1]=0
 for a in arms[2:]:
  net=Net(a).cuda();v,_=net(z,base)
  q,k=base.T
  assert torch.allclose(v[:,0],q) and torch.allclose(v[:,1],q+(1-q)*k)
  v[:,1].sum().backward()
  assert net.gates.grad[1]==0
 print('GATES PASS',flush=True)
def oldprob(d,inp,part):
 pin=cfg['pins'][d];old=ROOT.parent/cfg['base']/d/w.ARM
 leaf=old/('layer_%02d'%pin['layer'])
 if part=='train':
  assert m.sha(leaf/'best.pt')==pin['checkpoint_sha256']
  model=w.StateModel(5120).cuda()
  model.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True))
  # move only an individual trajectory batch at a time
  chunks=[];rows=inp.rows[part]
  with torch.no_grad():
   for ids,_ in w.batches(inp.data[part].records,list(range(len(rows)))):
    chunks.append(model.forward_batch(torch.cat([rows[i] for i in ids]).cuda(),[len(rows[i]) for i in ids]).cpu().numpy())
  prob=w.probability_array(np.concatenate(chunks))
 else:
  f=old/'test.npz' if part=='test' else leaf/'val.npz'
  assert m.sha(f)==pin['test_sha' if part=='test' else 'val_prediction_sha256']
  with np.load(f,allow_pickle=False) as z:
   check(z,inp.data[part]);prob=z['probability']
 q=prob[:,0];p=prob[:,:2].sum(1)
 k=np.divide(prob[:,1],1-q,out=np.zeros_like(q),where=q<1)
 assert np.allclose(q+(1-q)*k,p)
 return torch.tensor(np.stack([q,k.clip(0,1)],1),dtype=torch.float32,device='cuda'),np.stack([q,p],1)
def check(z,t):
 for k,v in [('position_id',t.keys),('y',t.y),('c',t.c)]:
  assert np.array_equal(z[k],v),k
def weights(meta,a,train):
 mask=np.isin(meta.g,train)
 y=meta.z.copy()
 if a!='E4':
  mask&=(meta.u|meta.r)
  y=np.maximum(y-2,0)
 weight=np.zeros(len(y))
 for k in range(4 if a=='E4' else 2):
  ix=mask&(y==k);counts=np.bincount(meta.g[ix])
  assert ix.any()
  weight[ix]=1/counts[meta.g[ix]]/np.count_nonzero(counts)
 weight*=np.isin(meta.g,train).sum()/weight.sum()
 return torch.tensor(y,device='cuda'),torch.tensor(weight,dtype=torch.float32,device='cuda')
@torch.no_grad()
def infer(net,x,b):
 net.eval()
 return torch.cat([net(x[i:i+4096],b[i:i+4096])[0] for i in range(0,len(x),4096)]).cpu().numpy()
def fit(d,a,l,train,valid,xt,xv,bt,bv,fold=None):
 path=ROOT/d/a/f'layer_{l:02d}'
 if fold is not None:path=path/f'fold_{fold}'
 path.mkdir(exist_ok=True,parents=True)
 done=path/'DONE.json'
 if done.exists():return m.rd(done)
 torch.manual_seed(43)
 net=Net(a).cuda()
 opt=torch.optim.Adam([dict(params=[net.P.weight,net.v],weight_decay=.01),dict(params=[net.gates],lr=.05)],lr=.001)
 rng=np.random.default_rng(43)
 ids=np.arange(len(train.ids))
 if fold is not None:
  group=np.asarray(train.data.group)
  if len(group)==len(train.y):group=group[np.r_[0,train.n.cumsum()[:-1]]]
  assert len(group)==len(ids)
  assignment=np.array([int(hashlib.sha256(('43'+str(g)).encode()).hexdigest(),16)%3 for g in group])
  ids=ids[assignment!=fold]
  held=assignment[train.g]==fold
  assert not set(group[assignment==fold])&set(group[ids])
 labels,weight=weights(train,a,ids)
 target=torch.tensor(np.stack([train.y,train.c],1),dtype=torch.float32,device='cuda')
 best=None;start=1;last=path/'last.pt'
 if last.exists():
  st=torch.load(last,map_location='cpu',weights_only=False)
  net.load_state_dict(st['model']);opt.load_state_dict(st['opt']);rng.bit_generator.state=st['rng'];best=st['best'];start=st['epoch']+1
 limit=5 if fold is not None else 30
 epoch=start-1
 for ep in range(start,limit+1):
  if best and ep-best['epoch']>6:break
  if time.time()>deadline-100:raise TimeoutError('budget')
  epoch=ep;net.train()
  losses=[]
  for group,_ in w.batches(train.data.records,rng.permutation(ids).tolist()):
   idx=torch.as_tensor(np.concatenate([train.ids[j] for j in group]),device='cuda')
   opt.zero_grad(set_to_none=True)
   val,s=net(xt[idx],bt[idx])
   ce=(F.cross_entropy(s/.1,labels[idx],reduction='none')*weight[idx]).mean()
   loss=ce if a in arms[:2] else .25*ce+F.binary_cross_entropy(val.clamp(1e-6,1-1e-6),target[idx])*2
   loss.backward();opt.step();losses.append(loss.detach())
  loss=float(torch.stack(losses).mean());assert np.isfinite(loss)
  if fold is not None:
   if ep==limit:
    v=infer(net,xt,bt);result=train.compare(v[:,0],held)
    write(done,result);return result
   continue
  v=infer(net,xv,bv);result=valid.report(a,v)
  score=result['cross'] if a in arms[:2] else .5*(result['step'][0]+result['prefix'][0])
  if best is None or score>best['score']:
   best=dict(layer=l,epoch=ep,score=score,val=result,gates=net.gates.tolist())
   m.atomic_torch(path/'best.pt',net.state_dict())
   snap(path/'val.npz',v=v,position_id=valid.data.keys,y=valid.y,c=valid.c)
  print(d,a,l,ep,round(loss,5),round(score,5),round(result['cross'],5),flush=True)
  m.atomic_torch(last,dict(model=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,best=best,epoch=ep))
 best.update(trained_epochs=epoch,checkpoint=m.sha(path/'best.pt'),val_sha=m.sha(path/'val.npz'))
 write(done,best)
 return best
def load(d,l,parts):
 inp=Inputs(d,l,parts)
 print('Loaded',d,l,parts,flush=True)
 return inp
def run(d):
 from concurrent.futures import ThreadPoolExecutor
 layers=cfg['layers'][d];home=ROOT/d
 home.mkdir(exist_ok=True,parents=True)
 lock=(home/'owner').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 meta={};base={};wd={};results={a:[] for a in arms};cv={}
 pool=ThreadPoolExecutor(1)
 task=pool.submit(load,d,layers[0],['train','val'])
 for j,l in enumerate(layers):
  inp=task.result();del task
  for part,t in inp.data.items():
   if j==0:
    meta[part]=Meta(t)
    base[part],v=oldprob(d,inp,part)
    if part=='val':wd[part]=meta[part].report('WD',v,True)
   else:assert np.array_equal(t.keys,meta[part].data.keys)
  assert not set(meta['train'].data.group)&set(meta['val'].data.group)
  xt,xv=[feature(inp.rows[p]) for p in ['train','val']]
  print('VRAM',torch.cuda.mem_get_info(),flush=True)
  del inp
  if j<2:task=pool.submit(load,d,layers[j+1],['train','val'])
  args=(meta['train'],meta['val'],xt,xv,base['train'],base['val'])
  if j==0:
   for a in arms[:2]:
    cv[a]=[fit(d,a,l,*args,fold=i) for i in range(3)]
    print('CV',a,[k['cross'] for k in cv[a]],flush=True)
   write(home/'CV.json',cv)
  for a in arms:
   results[a].append(fit(d,a,l,*args))
  del args,xt,xv
  gc.collect();torch.cuda.empty_cache()
 selected={a:max(results[a],key=lambda k:k['score']) for a in arms}
 freeze=home/'FROZEN.json'
 if freeze.exists():assert m.rd(freeze)==selected
 else:write(freeze,selected)
 print('FROZEN',[(a,k['layer'],k['score']) for a,k in selected.items()],flush=True)
 for l in sorted({k['layer'] for k in selected.values()}):
  inp=load(d,l,['test']);t=inp.data['test']
  if 'test' not in base:
   assert not (set(t.group)&(set(meta['train'].data.group)|set(meta['val'].data.group)))
   meta['test']=Meta(t)
   base['test'],v=oldprob(d,inp,'test')
   wd['test']=meta['test'].report('WD',v,True)
  else:assert np.array_equal(t.keys,meta['test'].data.keys)
  x=feature(inp.rows['test'])
  for a,b in selected.items():
   if b['layer']!=l:continue
   out=home/a;leaf=out/f'layer_{l:02d}';f=out/'test.npz'
   assert m.sha(leaf/'best.pt')==b['checkpoint'] and m.sha(leaf/'val.npz')==b['val_sha']
   if not f.exists():
    assert not (out/'TEST_STARTED.json').exists()
    net=Net(a).cuda();net.load_state_dict(torch.load(leaf/'best.pt',map_location='cuda',weights_only=True))
    write(out/'TEST_STARTED.json',b)
    v=infer(net,x,base['test'])
    snap(f,position_id=t.keys,y=t.y,c=t.c,v=v)
   with np.load(f,allow_pickle=False) as z:
    check(z,t);test=meta['test'].report(a,z['v'],True)
   with np.load(leaf/'val.npz',allow_pickle=False) as z:
    check(z,meta['val'].data);assert meta['val'].report(a,z['v'],True)==b['val']
   record=dict(domain=d,arm=a,selection=b,candidates=results[a],cv=cv.get(a),control=wd,test=test,sha=m.sha(f),n=len(t.y),status='SAVED_CHECKED',source=m.sha(HERE/'proto.py'),split=cfg['split_sha256'])
   write(out/'CHECKED.json',record)
  del x,inp
 print('COMPLETE',d,flush=True)
if __name__=='__main__':
 deadline=m.rd(ROOT/'BUDGET.json')['deadline']
 m.setup();gate()
 run(['Science','Logic','Factuality'][int(sys.argv[1])])

