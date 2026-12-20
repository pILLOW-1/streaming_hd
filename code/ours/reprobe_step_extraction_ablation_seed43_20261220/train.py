from base import *
from events import Arm,gather,F,prepare
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
if dom=='Science':
 import buffered_bf as fast_bf
 Inputs=fast_bf.enable()
 prepare=fast_bf.prepare
root=ROOT/dom;root.mkdir(exist_ok=True)
job=sys.argv[2]
lock=(root/(job+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
limit=m.rd(ROOT/'BUDGET.json')['deadline']-105
def note(**kw):
 kw.update(t=time.time(),domain=dom,peak=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(root/(job+'.status.json'),kw);print(json.dumps(kw),flush=True)
m.setup();torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(False)
keys=cfg['variants']
dep=int(job);assert dep==cfg['layers'][dom]
dr=root/job
def load(parts):
 note(stage='load',parts=parts)
 if dom=='Science':
  from pathlib import Path
  limits=[Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]
  cap=next((int(f.read_text()) for f in limits if f.exists() and f.read_text().strip().isdigit()),int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024)
  data=Inputs(dom,dep,parts,cap<43*1024**3)
 else:data=Inputs(dom,dep,parts)
 for part in parts:data.rows[part]=prepare(data.rows[part])
 return data

import math,gc
from sklearn.metrics import average_precision_score
dr.mkdir(exist_ok=True)
for k in keys:(dr/k).mkdir(exist_ok=True)
def chunks(rows,idx):
 z,lens,starts=rows[:3]
 assert lens.min()>0
 idx=idx[np.argsort(lens[idx])]
 while len(idx):
  n=min(len(idx),max(1,int(8192/max(lens[idx[0]],64))))
  while n>1 and (n*lens[idx[n-1]]>12288 or n*lens[idx[n-1]]**2>12000000):n=(n+1)//2
  i,idx=idx[:n],idx[n:]
  j=np.arange(lens[i].max())
  valid=j[None,:]<lens[i,None]
  x=gather(z,np.where(valid,starts[i,None]+j,0))
  yield i,x.float(),torch.as_tensor(valid,device='cuda')
def metrics(y,p):
 return dict(AUROC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)),BCE=float(log_loss(y,p,labels=[0,1])))
def check(data,path):
 with np.load(path) as f:
  ids=f['position_id'];p=f['probability']
  assert np.array_equal(ids,data.keys) and len(set(ids))==len(ids)
  assert np.array_equal(ids,[r['sample_id']+':'+str(i) for r in data.records for i in r['retained_original_step_ids']])
  assert np.array_equal(data.y,f['y']) and p.shape==data.y.shape and np.isfinite(p).all()
  return metrics(data.y,p)
nets={};opt={}
for k in keys:
 torch.manual_seed(42)
 n=nets[k]=Arm(k).cuda()
 opt[k]=torch.optim.AdamW([dict(params=[v for v in n.parameters() if v.ndim==dim],weight_decay=.1 if dim==2 else 0.) for dim in [1,2]],lr=.0005)
@torch.no_grad()
def evaluate(inp,part):
 data=inp.data[part]
 for n in nets.values():n.eval()
 out={k:np.zeros(len(data.y),dtype=np.float64) for k in keys}
 for i,x,mask in chunks(inp.rows[part],np.arange(len(data.y))):
  for k,n in nets.items():out[k][i]=torch.sigmoid(-n(x,mask).double()).cpu().numpy()
 return out
def fit(inp):
 data=inp.data['train'];va=inp.data['val']
 count=len(data.y);steps=math.ceil(count/128);total=steps*5;warm=math.ceil(.05*total)
 path=dr/'resume.pt';best={};rng=np.random.default_rng(42);epoch=1;pos=0;order=rng.permutation(count)
 if path.exists():
  a=torch.load(path,weights_only=False)
  for k in keys:
   nets[k].load_state_dict(a['net'][k]);opt[k].load_state_dict(a['opt'][k])
  epoch,pos,order,best=a['epoch'],a['pos'],a['order'],a['best']
  rng.bit_generator.state=a['rng'];torch.cuda.set_rng_state(a['cuda']);torch.set_rng_state(a['cpu'])
 def save():
  m.atomic_torch(path,dict(net={k:n.state_dict()for k,n in nets.items()},opt={k:o.state_dict()for k,o in opt.items()},epoch=epoch,pos=pos,order=order,best=best,rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state()))
 while epoch<=5:
  for n in nets.values():n.train()
  while pos<count:
   if time.time()>limit:save();sys.exit()
   ix=order[pos:pos+128];u=(epoch-1)*steps+pos//128
   for o in opt.values():o.zero_grad(set_to_none=True)
   for i,x,mask in chunks(inp.rows['train'],ix):
    target=1-torch.as_tensor(data.y[i],device='cuda',dtype=torch.float32)
    for k,n in nets.items():
     loss=F.binary_cross_entropy_with_logits(n(x,mask),target,pos_weight=x.new_tensor(3.),reduction='sum')/len(ix)
     loss.backward()
   for k,o in opt.items():
    torch.nn.utils.clip_grad_norm_(nets[k].parameters(),1.,error_if_nonfinite=True)
    for g in o.param_groups:g['lr']=.0005*((u+1)/warm if u<warm else (total-u)/(total-warm))
    o.step()
   pos+=len(ix)
   if u%50==0:note(stage='fit',epoch=epoch,pos=pos,count=count)
  for k,p in evaluate(inp,'val').items():
   a=metrics(va.y,p);rank=[a['AUROC'],a['AP'],-a['BCE']]
   if k not in best or rank>best[k]['rank']:
    dst=dr/k
    m.atomic_torch(dst/'best.pt',nets[k].state_dict())
    snap(dst/'val.npz',position_id=va.keys,y=va.y,probability=p)
    best[k]=dict(epoch=epoch,layer=dep,sha=m.sha(dst/'best.pt'),valsha=m.sha(dst/'val.npz'),rank=rank)
  note(stage='val',epoch=epoch,best={k:z['rank'][0] for k,z in best.items()})
  epoch+=1;pos=0;order=rng.permutation(count);save()
 write(dr/'frozen.json',best)
if not (dr/'frozen.json').exists():
 inp=load(['train','val'])
 assert not set(inp.data['train'].group)&set(inp.data['val'].group)
 write(root/'proof.json',inp.proof)
 fit(inp)
 del inp,opt;gc.collect();torch.cuda.empty_cache()
best=m.rd(dr/'frozen.json');va=m.Dataset(dom,'val');results={}
for k,z in best.items():
 dst=dr/k
 assert m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
 nets[k].load_state_dict(torch.load(dst/'best.pt',weights_only=True))
 a=check(va,dst/'val.npz');assert a['AUROC']==z['rank'][0]
 results[k]=dict(domain=dom,selection=z,val=a)
if time.time()>limit:sys.exit()
inp=load(['test']);te=inp.data['test']
assert not set(te.group)&(set(va.group)|set(m.Dataset(dom,'train').group))
(dr/'TEST_STARTED').open('x').close()
for k,p in evaluate(inp,'test').items():
 out=dr/k/'test.npz'
 snap(out,position_id=te.keys,y=te.y,probability=p)
 results[k].update(test=check(te,out),test_evaluations=1,positions=len(te.y),sha=m.sha(out),replay='waived')
write(root/'tested.json',results);note(stage='test_verified')
