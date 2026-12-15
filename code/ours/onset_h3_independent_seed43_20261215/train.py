from base import *
from events import History,_NativeFilter,F,nn
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
root=ROOT/dom;root.mkdir(exist_ok=True)
job=sys.argv[2];phase=sys.argv[3];root0=root;root=root/phase;root.mkdir(exist_ok=True)
lock=(root/(job+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
limit=m.rd(ROOT/'BUDGET.json')['deadline']-105
def note(**kw):
 kw.update(t=time.time(),domain=dom,peak=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(root/(job+'.status.json'),kw);print(json.dumps(kw),flush=True)
def validate(data,out,prob):
 with np.load(out,allow_pickle=False) as f:
  assert np.array_equal(f['position_id'],data.keys) and len(set(data.keys))==len(data.keys)
  assert np.array_equal(f['y'],data.y) and np.array_equal(f['c'],data.c)
  arr=f['probability']; assert np.allclose(arr,prob) and np.isfinite(arr).all() and arr.min()>=0 and np.allclose(arr.sum(1),1)
  result={};hist=[]
  for rec in data.records:
   ids=rec['retained_original_step_ids'];assert all(i<j for i,j in zip(ids,ids[1:]))
   hist.extend(np.maximum.accumulate([0]+list(rec['prefix_hallucination'][:-1])))
  assert np.array_equal(data.keys,[r['sample_id']+':'+str(i) for r in data.records for i in r['retained_original_step_ids']])
  h=np.asarray(hist,bool)
  for key,t,v in [('step',data.y,arr[:,0]),('prefix',data.c,arr[:,:2].sum(1))]:
   y=np.array(t,bool);a=y|~h;b=y|h;r=h[~y].mean()
   def auc(idx):return float(roc_auc_score(y[idx],v[idx]))
   overall,pre,post=auc(slice(None)),auc(a),auc(b)
   assert abs(overall-(1-r)*pre-r*post)<1e-10
   # Independent saved-score pair count including ties.
   neg=np.sort(v[~y]);pos=v[y]
   assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-overall)<1e-10
   result[key]=dict(AUROC=overall,A_pre=pre,A_post=post,r=float(r))
  return result
m.setup();torch.use_deterministic_algorithms(False)
from sklearn.metrics import average_precision_score
import shutil
def rank(z):return tuple(z['rank'])
def choice(phase):
 candidates=[m.rd(root0/phase/str(i)/'frozen.json') for i in range(1,65)]
 assert [z['layer'] for z in candidates]==list(range(1,65))
 return max(candidates,key=rank)
def loadnet(ph,z):
 path=root0/ph/str(z['layer'])/'best.pt'
 assert m.sha(path)==z['sha']
 net=Net(ph).cuda();net.load_state_dict(torch.load(path,weights_only=True));return net.eval()
class Net(nn.Module):
 def __init__(self,ph):
  super().__init__();self.ph=ph
  if ph=='Step':self.step=nn.Linear(5120,1)
  else:
   self.w=nn.Linear(5120,2);self.u=nn.Parameter(torch.zeros(2,5120));self.v=nn.Parameter(torch.zeros(2,5120))
 def forward(self,b):
  x,m,q,l=b
  if self.ph=='Step':return self.step(x).flatten().double()
  a=self.w(x)+F.linear(m,self.u)
  delta=History.apply(torch.cat([q.sigmoid().float(),F.linear(x,self.v),F.linear(m,self.v)],1),l)
  return _NativeFilter.apply(torch.cat([q,(a+delta).double()],1),l)[:,1]
def prepare(xs,logits):
 out=[];i=0
 for x in xs:
  n=len(x);u=torch.zeros_like(x) if logits is not None else None
  if u is not None:u[1:]=x[:-1].cumsum(0)/torch.arange(1,n)[:,None]
  out.append((x,u,None if logits is None else logits[i:i+n,None]));i+=n
 assert logits is None or (len(logits)==i and not logits.requires_grad)
 return out
def block(rows,ids):
 z=[rows[i] for i in ids]
 return (*[torch.cat(a).cuda() if a[0] is not None else None for a in zip(*z)],tuple(len(v[0]) for v in z))
@torch.no_grad()
def predict(net,rows,data):
 net.eval()
 return torch.cat([net(block(rows,ids)).cpu() for ids,_ in batches(data.records,list(range(len(rows))))])
def fetch(dep):
 # Host-local reuse only, without touching the original volume.
 cache=Path('/tmp')/HERE.name/dom/str(dep);cache.mkdir(parents=True,exist_ok=True)
 cp=cache/'pools.pt';meta=cache/'cache.json'
 if phase!='Step' and meta.is_file():
  info=m.rd(meta);assert info['sha']==m.sha(cp)
  data={p:m.Dataset(dom,p) for p in ['train','val']}
  rows=torch.load(cp,map_location='cpu',weights_only=True)
  for k,d in data.items():assert info[k]==hashlib.sha256(json.dumps(list(map(str,d.keys))).encode()).hexdigest()
  return data,rows,info['proof']
 inp=Inputs(dom,dep,['train','val'])
 if phase=='Step' and shutil.disk_usage(cache).free>8*2**30:
  m.atomic_torch(cp,inp.rows)
  write(meta,dict(sha=m.sha(cp),proof=inp.proof,**{k:hashlib.sha256(json.dumps(list(map(str,d.keys))).encode()).hexdigest() for k,d in inp.data.items()}))
 return inp.data,inp.rows,inp.proof
def fit(dep):
 dr=root/str(dep);dr.mkdir(exist_ok=True);path=dr/'resume.pt'
 note(stage='load',dep=dep)
 data,x,proof=fetch(dep);tr,va=data['train'],data['val']
 assert not set(tr.group)&set(va.group)
 step=phase=='Step';rows={}
 for part,d in data.items():
  q=None
  if not step:
   f=root0/'Step'/f'{part}.npz';assert m.sha(f)==frozen[part]
   with np.load(f) as a:
    assert np.array_equal(a['position_id'],d.keys)
    q=torch.from_numpy(a['z'])
  rows[part]=prepare(x[part],q)
 y=torch.as_tensor(tr.y if step else tr.c,device='cuda',dtype=torch.double)
 target=va.y if step else va.c
 ends=np.r_[0,np.cumsum([len(r[0])for r in rows['train']])]
 torch.manual_seed(42);net=Net(phase).cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
 rng=np.random.default_rng(42);epoch=1;best=None;order=None;pos=0
 def save():
  m.atomic_torch(path,dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,order=order,epoch=epoch,pos=pos,best=best,proof=proof,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
 if path.exists():
  s=torch.load(path,map_location='cpu',weights_only=False);assert s['proof']==proof
  net.load_state_dict(s['net']);opt.load_state_dict(s['opt']);rng.bit_generator.state=s['rng']
  torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['gpu'])
  order,epoch,pos,best=[s[k] for k in ('order','epoch','pos','best')]
 save();last=time.time()
 while epoch<=100:
  if order is None:order=rng.permutation(len(tr.records)).tolist()
  net.train()
  for ids,end in batches(tr.records,order,pos):
   if time.time()>limit:save();sys.exit(0)
   ix=np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids])
   opt.zero_grad(set_to_none=True);v=net(block(rows['train'],ids))
   loss=(F.binary_cross_entropy_with_logits if step else F.binary_cross_entropy)(v,y[ix])
   assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True);opt.step();pos=end
   if time.time()-last>60:save();last=time.time()
  z=predict(net,rows['val'],va);scores=(z.sigmoid() if step else z).numpy()
  r=[float(roc_auc_score(target,scores)),float(average_precision_score(target,scores)),-float(log_loss(target,scores))]
  if best is None or r>best['rank']:
   m.atomic_torch(dr/'best.pt',net.state_dict());snap(dr/'val.npz',z=z.numpy(),position_id=va.keys)
   best=dict(layer=dep,epoch=epoch,rank=r,sha=m.sha(dr/'best.pt'),valsha=m.sha(dr/'val.npz'))
  note(stage='val',dep=dep,epoch=epoch,best=best['epoch'])
  if epoch-best['epoch']>=10 or epoch==100:break
  epoch+=1;order=None;pos=0
 save();write(dr/'frozen.json',dict(best,trained_epochs=epoch,proof=proof))
def finish():
 z=choice(phase);dep=z['layer'];dr=root/str(dep)
 assert m.sha(dr/'val.npz')==z['valsha']
 net=loadnet(phase,z)
 with np.load(dr/'val.npz') as a:
  va=m.Dataset(dom,'val');assert np.array_equal(a['position_id'],va.keys)
  v=torch.from_numpy(a['z'])
 if phase=='Step':
  inp=Inputs(dom,dep,['train']);tr=inp.data['train']
  assert not set(tr.group)&set(va.group)
  t=predict(net,prepare(inp.rows['train'],None),tr)
  assert torch.isfinite(t).all() and torch.isfinite(v).all()
  snap(root/'train.npz',z=t.numpy(),position_id=tr.keys)
  snap(root/'val.npz',z=v.numpy(),position_id=va.keys)
  write(root/'selected.json',dict(choice=z,train=m.sha(root/'train.npz'),val=m.sha(root/'val.npz')))
  return
 with np.load(root0/'Step'/'val.npz') as a:q=torch.from_numpy(a['z']).sigmoid()
 def joint(q,p):return probability_array(torch.stack((q,p),1).numpy())
 pr=joint(q,v);snap(root/'val.npz',probability=pr,position_id=va.keys,y=va.y,c=va.c)
 val=validate(va,root/'val.npz',pr)
 assert abs(val['prefix']['AUROC']-z['rank'][0])<1e-9 and abs(val['step']['AUROC']-frozen['choice']['rank'][0])<1e-9
 write(root/'selected.json',dict(step=frozen['choice'],prefix=z))
 l=frozen['choice']['layer'];sn=loadnet('Step',frozen['choice'])
 a=Inputs(dom,l,['test']);b=a if dep==l else Inputs(dom,dep,['test'])
 te=a.data['test'];assert np.array_equal(te.keys,b.data['test'].keys)
 assert not set(te.group)&(set(va.group)|set(m.Dataset(dom,'train').group))
 if time.time()>limit:sys.exit(0)
 (root/'TEST_STARTED').open('x').close()
 logit=predict(sn,prepare(a.rows['test'],None),te)
 p=predict(net,prepare(b.rows['test'],logit),te)
 pr=joint(logit.sigmoid(),p)
 snap(root/'test.npz',probability=pr,position_id=te.keys,y=te.y,c=te.c)
 test=validate(te,root/'test.npz',pr)
 write(root0/'result.json',dict(domain=dom,step=l,prefix=dep,step_epoch=frozen['choice']['epoch'],prefix_epoch=z['epoch'],val=val,test=test,n=len(te.y),sha=m.sha(root/'test.npz'),replay='waived'))
if phase!='Step':frozen=m.rd(root0/'Step'/'selected.json')
if job=='finish':finish()
else:
 slot=job.split('_')[0]
 while time.time()<limit-45:
  order=sorted(range(1,65),key=lambda i: (not (Path('/tmp')/HERE.name/dom/str(i)/'cache.json').is_file(),i))
  for dep in order:
   if (root/str(dep)/'frozen.json').exists():continue
   try:(root/f'claim{dep}').mkdir()
   except FileExistsError:continue
   write(root/f'claim{dep}'/'owner.json',dict(slot=slot,job=job))
   fit(dep);torch.cuda.empty_cache();break
  else:break
note(stage='finished')
