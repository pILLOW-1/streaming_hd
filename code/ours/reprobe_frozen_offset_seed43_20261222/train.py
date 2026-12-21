import fit as h
import sys,gc,json,time,hashlib,shutil
from pathlib import Path
import numpy as np, torch

cfg=h.m.rd(h.HERE/'config.json')
for name,sha in cfg['historical_sha256'].items():assert h.m.sha(h.HERE/name)==sha
dom=h.dom;i=int(sys.argv[2]);assert cfg['layers'][dom]==i
h.m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
root=Path('/tmp')/h.HERE.name/dom
root.mkdir(exist_ok=True,parents=True)
key='ReProbe';original=h.make
def note(stage,**kw):
 v=dict(stage=stage,domain=dom,t=time.time(),**kw)
 h.save(root/(str(i)+'.status.json'),v);print(json.dumps(v),flush=True)
def load(parts):
 note('load',parts=parts)
 if dom=='Science':
  import buffered_bf as bf
  cap=Path('/sys/fs/cgroup/memory.max')
  use_disk=not cap.exists() or (cap.read_text().strip().isdigit() and int(cap.read_text())<43*1024**3)
  data=bf.enable()(dom,i,parts,use_disk)
  def pack(part):
   p=h.Pack.__new__(h.Pack);p.d=data.data[part]
   p.z,p.lens,p.end,p.tr,p.e=data.rows[part]
   if p.end[-1]<700000:p.z=p.z.cuda()
   assert p.tr[-1]==len(p.d.y)
   return p
 else:
  data=h.Inputs(dom,i,parts)
  def pack(part):
   import buffered_bf as bf
   e=torch.cat([bf.exp3(z,ns) for z,ns in data.rows[part]])
   p=h.Pack(data,part);p.e=e;return p
 h.save(root/(parts[0]+'_proof.json'),data.proof)
 return [pack(part) for part in parts]
from sklearn.metrics import roc_auc_score
import math,os
out=h.R/dom;out.mkdir(exist_ok=True)
pin=cfg['pins'][dom]
ref=h.R.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/dom/'CurrentStepFilterWD1e2'
leaf=ref/f'layer_{i:02d}'
assert h.m.sha(leaf/'best.pt')==pin['checkpoint']
w=torch.load(leaf/'best.pt',map_location='cpu',weights_only=True)
def logits(p):
 return torch.cat([torch.nn.functional.linear(p.e.float(),w[k+'.weight'],w[k+'.bias']) for k in ['step','recovery','reentry']],1)
def recur(q,r,t,g):
 a=np.empty(len(q));last=None
 for j,k in enumerate(g):
  if k!=last:u=v=0.;last=k
  u,v=q[j]+(1-q[j])*(u*(1-r[j])+v*t[j]),(1-q[j])*(u*r[j]+v*(1-t[j]))
  a[j]=u
 assert (a>=q-1e-8).all() and (a<=1.000001).all()
 return a
def score(d,q,p):
 return [float(roc_auc_score(y,x)) for y,x in [(d.y,q),(d.c,p)]]
def check(d,path):
 h.labels(d,key)
 with np.load(path) as a:
  for k,v in [('position_id',d.keys),('y',d.y),('c',d.c)]:assert np.array_equal(a[k].reshape(-1),v),k
  q,p=(a['step'],a['prefix']) if 'step' in a else (a['probability'][:,0],a['probability'][:,:2].sum(1))
 return q.flatten().astype(float),p.flatten().astype(float)
def logit(q):
 q=np.clip(q,1e-7,1-1e-7);return np.log(q)-np.log1p(-q)
def amend(q,a,x):
 return 1/(1+np.exp(-np.clip(logit(q)+a*x,-80,80)))
@torch.no_grad()
def predict(net,d):
 net.eval();z=np.full(len(d.d.y),np.nan)
 for j,x in h.batches(net,key,d,np.arange(len(z)),False):z[j]=x.cpu().numpy()
 assert np.isfinite(z).all()
 return z
def savept(name,obj):
 f=out/name;tmp=f.with_suffix('.pending');torch.save(obj,tmp);tmp.replace(f)
tr,va=load(['train','val']);groups=set(tr.d.group)|set(va.d.group)
assert not set(tr.d.group)&set(va.d.group)
q,p=check(va.d,leaf/'val.npz')
q0,r,t=logits(va).sigmoid().double().numpy().T
assert abs(q-q0).max()<.001 and abs(recur(q,r,t,va.d.group)-p).max()<.001
base=score(va.d,q,p);best=(0.,0.,0,0);sel=dict(epoch=0,scale=0.,val=base)
torch.manual_seed(42);rng=np.random.default_rng(42)
net=h.make(key,5120).cuda();torch.nn.init.zeros_(net.readout[-1].weight);torch.nn.init.zeros_(net.readout[-1].bias)
opt=torch.optim.AdamW([dict(params=[v for v in net.parameters() if v.ndim>1]),dict(params=[v for v in net.parameters() if v.ndim==1],weight_decay=0.)],lr=.0005,weight_decay=.1,fused=True)
z=logits(tr)[:,0].cuda();y=torch.tensor(h.labels(tr.d,key),device='cuda',dtype=torch.float32)
nb=math.ceil(len(y)/128);total=5*nb;warm=math.ceil(total*.05);curve=[]
note('ready',base=base,batches=nb)
for ep in range(1,6):
 net.train();order=rng.permutation(len(y))
 for b in range(nb):
  ids=order[b*128:(b+1)*128];opt.zero_grad(set_to_none=True)
  for ix,v in h.batches(net,key,tr,ids,True):
   (h.F.binary_cross_entropy_with_logits(z[ix]+v,y[ix],reduction='sum')/len(ids)).backward()
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
  u=(ep-1)*nb+b
  for group in opt.param_groups:group['lr']=.0005*((u+1)/warm if u<warm else (total-u)/(total-warm))
  opt.step()
  if time.time()>h.deadline-170:
   savept('resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),order=order,epoch=ep,batch=b,rng=rng.bit_generator.state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),selection=sel,curve=curve));sys.exit(75)
 x=predict(net,va)
 for a in cfg['scales']:
  qq=amend(q,a,x);v=score(va.d,qq,recur(qq,r,t,va.d.group));gain=np.subtract(v,base)
  curve.append(dict(epoch=ep,scale=a,val=v))
  rank=(float(min(gain)),float(sum(gain)),-a,-ep)
  if rank>best:
   best=rank;sel=curve[-1];savept('best.pt',net.state_dict())
   np.savez(out/'val.npz',position_id=va.d.keys,y=va.d.y,c=va.d.c,step=qq,prefix=recur(qq,r,t,va.d.group))
 note('epoch',ep=ep,best=sel)
a=sel['scale'];record=dict(domain=dom,layer=i,control_val=base,selected=sel,curve=curve,weights=h.m.sha(out/'best.pt') if a else None)
h.save(out/'frozen.json',record)
del tr,va,opt;gc.collect();torch.cuda.empty_cache()
if time.time()>h.deadline-145:sys.exit(75)
if a:
 te,=load(['test']);d=te.d
 assert h.m.sha(out/'best.pt')==record['weights']
 net.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
else:d=h.m.Dataset(dom,'test')
assert not groups&set(d.group)
f=ref/'test.npz';assert h.m.sha(f)==pin['testsha']
q,p=check(d,f);assert len(q)==pin['n']
if a:
 e=h.R.parent/'oracle_step_saved_seed43_20261215'/dom/'events.npz';assert h.m.sha(e)==pin['sha']
 with np.load(e) as zz:
  assert np.array_equal(d.keys,zz['position_id']) and zz['ck']==pin['checkpoint']
  _,r,t=zz['prob'].astype(float).T
 assert abs(recur(q,r,t,d.group)-p).max()<.001
 (out/'TEST_STARTED').touch(exist_ok=False)
 x=predict(net,te);qq=amend(q,a,x);pp=recur(qq,r,t,d.group)
else:qq,pp=q,p
file=out/'test.npz'
np.savez_compressed(file,position_id=d.keys,y=d.y,c=d.c,step=qq,prefix=pp)
record.update(control_test=score(d,q,p),test=score(d,qq,pp),test_evaluations=int(a>0),positions=len(q),prediction_sha256=h.m.sha(file),replay='waived')
h.save(out/'tested.json',record);note('tested',test=record['test'])
