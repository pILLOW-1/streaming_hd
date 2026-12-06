"""Fixed exponential remains unchanged; only complete-trajectory batches differ."""
import os,sys,json,time,hashlib,fcntl,random,importlib.util,resource
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/fixed_exponential_block_batch_seed43_20261207');BATCH=256;ARM='FixedExponentialBlocks256';SHARED_INPUTS={}
REF=Path('/workspace/qwen_relation/results/a2_without_error_memory_20261130/code')
sys.path.insert(0,str(REF));spec=importlib.util.spec_from_file_location('fixed_reference',REF/'worker.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
m=ref.m;m.HERE=HERE;m.SCRATCH=Path('/tmp/fixed_exponential_block_batch_seed43_20261207')
from pooling import pools
torch.set_num_threads(1)
def rd(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def checkpoint(p,v):q=p.with_suffix('.pending');torch.save(v,q);q.replace(p)
_DEADLINE=None;_STOP_CHECK=0.;_STOP_VALUE=False
def stopped():
 global _DEADLINE,_STOP_CHECK,_STOP_VALUE
 now=time.time()
 if _DEADLINE is None:_DEADLINE=rd(ROOT/'BUDGET.json')['deadline']
 if now>=_DEADLINE-45:return True
 if now-_STOP_CHECK>=1.:_STOP_VALUE=(ROOT/'STOP').exists();_STOP_CHECK=now
 return _STOP_VALUE

class TrajectoryHeads(ref.original.NoMemoryHeads):
 def forward(self,paired):
  e,c=paired.split(5120,dim=1);return super().forward(e,c)
def model():return TrajectoryHeads(5120)
def batches(records,rng,order=None,start=0):
 order=rng.permutation(len(records)).tolist() if order is None else order
 offsets=np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in records])]
 flat=np.concatenate([np.arange(offsets[k],offsets[k+1])for k in order])
 for begin in range(start,len(flat),BATCH):yield flat[begin:begin+BATCH],order,min(begin+BATCH,len(flat))

class Inputs:
 def __init__(self,domain,layer,parts):
  self.data={p:m.Dataset(domain,p) for p in parts};self.values={};self.proof=[]
  if domain!='Science':
   for part,d in self.data.items():
    e,c,_,_=ref.features(d,layer,'cpu');self.values[part]=(e,c)
   self.proof=[dict(reference_loader=sha(REF/'worker.py'),reference_architecture=sha(REF/'worker_disk.py'))]
  else:
   base=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');mf=rd(base/'SCIENCE_MANIFEST.json');close=rd(base/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
   from source_cache import get_cache
   identities=get_cache(sha(base/'SCIENCE_MANIFEST.json'))
   pins={r['sample_id']:r for r in mf['files']};source=Path(close['destination']);verified=Path('/workspace/.science_copy_control_20261203/verified')
   self.proof=[dict(manifest_sha256=sha(base/'SCIENCE_MANIFEST.json'),copy_sha256=sha(base/'COPY_ACCEPTANCE.json'),originals_retained=True)]
   def row_pool(row):
    pin=pins[row['sample_id']];p=source/pin['relative_path'];st=p.stat();v=identities[pin['sample_id']]['verified'];assert v['status']=='verified' and v['SHA256']==pin['SHA256'] and [st.st_size,st.st_mtime_ns,st.st_ino]==v['signature'][:3]
    assert row['native_input_SHA256']==pin['native_input_SHA256'];assert len(pin['shape'])==3 and pin['shape'][0]==64 and pin['shape'][2]==5120
    ids=row['retained_original_step_ids'];spans=[row['all_spans'][i] for i in ids];length=spans[-1][1]-row['origin']
    from direct_io import read_visible
    visible=read_visible(p,identities[pin['sample_id']]['data_offset'],pin['shape'],layer,length);assert np.isfinite(visible).all()
    pooled=pools(visible,spans,row['origin'],('step_exp','prefix_exp'));return pooled['step_exp'],pooled['prefix_exp']
   from concurrent.futures import ThreadPoolExecutor
   for part,d in self.data.items():
    with ThreadPoolExecutor(max_workers=2) as pool:values=list(pool.map(row_pool,d.records))
    self.values[part]=tuple(torch.from_numpy(np.concatenate([v[k] for v in values])) for k in [0,1]);print('POOLED',domain,layer,part,len(d.y),flush=True)
  for part,(e,c) in self.values.items():
   assert e.dtype==c.dtype==torch.float32 and e.shape==c.shape==(len(self.data[part].y),5120)
   self.values[part]=(e.cuda(),c.cuda())
 def forward(self,net,part,indices):
  e,c=self.values[part];i=torch.as_tensor(indices,device='cuda');return net(torch.cat([e[i],c[i]],1))
@torch.inference_mode()
def predict(net,x,part):
 net.eval();return np.concatenate([x.forward(net,part,np.arange(i,min(i+4096,len(x.data[part].y)))).exp().cpu().numpy() for i in range(0,len(x.data[part].y),4096)])
def gate():
 m.setup();torch.manual_seed(42);a=model();torch.manual_seed(42);b=ref.original.NoMemoryHeads(5120)
 assert sum(p.numel() for p in a.parameters())==10242
 assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
 e=torch.randn(11,5120);c=torch.randn_like(e);i=torch.arange(11);torch.testing.assert_close(a(torch.cat([e,c],1)),b(e,c,i,i),rtol=0,atol=0)
 rows=[dict(retained_original_step_ids=list(range(n)))for n in [80,120,100,301,2]]
 global BATCH
 for size in [256,512]:
  BATCH=size;rng=np.random.default_rng(42);groups=list(batches(rows,rng,order=[0,1,2,3,4]))
  assert [len(v[0])for v in groups]==([256,256,91]if size==256 else[512,91])
  assert np.array_equal(np.concatenate([v[0]for v in groups]),np.arange(603))
  for j,(_,order,end)in enumerate(groups):
   rest=list(batches(rows,rng,order=order,start=end));assert np.array_equal(np.concatenate([v[0]for v in rest])if rest else np.array([],dtype=int),np.arange(end,603))
 write(ROOT/'reports/MODEL_BATCH_GATE.json',dict(status='PASS',parameters=10242,exact_original_initialization=True,exact_original_forward=True,fixed256_and512=True,mixed_trajectory_chunks=True,complete_unique_epoch=True,resume_pointer_exact=True,reference_worker=sha(REF/'worker.py'),reference_architecture=sha(REF/'worker_disk.py'),pooling=sha(Path(sys.modules['pooling'].__file__))))

def fit(domain,layer):
 out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'DONE.json').exists() or stopped():return
  t=time.time();x=SHARED_INPUTS.get((domain,layer))
  if x is None:x=Inputs(domain,layer,['train','val']);SHARED_INPUTS[(domain,layer)]=x
  train=x.data['train'];assert not set(train.group)&set(x.data['val'].group)
  pins=dict(batch_positions=BATCH,split=sha(HERE/'SPLIT.json'),worker=sha(__file__),config=sha(HERE/'config.json'),reference_model=sha(REF/'worker_disk.py'),sources=x.proof);write(out/'INPUT_PINS.json',pins)
  m.setup();torch.manual_seed(42);random.seed(42);np.random.seed(42);rng=np.random.default_rng(42);net=model().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001);best=None;epoch0=0;mid=(out/'mid_epoch.pt').exists();p=out/('mid_epoch.pt' if mid else 'resume.pt')
  if p.exists():
   state=torch.load(p,map_location='cpu',weights_only=False);assert state['pins']==pins;net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);best=state['best'];epoch0=state['epoch']-int(mid);rng.bit_generator.state=state['order_rng'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
  print('FIT_READY',domain,layer,'load_seconds',time.time()-t,flush=True)
  labels=torch.as_tensor(np.where(train.y,0,np.where(train.c,1,2)),device='cuda',dtype=torch.long)
  for epoch in range(epoch0+1,101):
   if stopped():return
   net.train();t=time.time();kwargs=dict(order=state['order'],start=state['next_position']) if mid else {};mid=False;loss_total=torch.zeros((),device='cuda',dtype=torch.float64);finite=torch.ones((),device='cuda',dtype=torch.bool);n_total=0
   for indices,order,nextpos in batches(train.records,rng,**kwargs):
    opt.zero_grad(set_to_none=True);lp=x.forward(net,'train',indices);loss=torch.nn.functional.nll_loss(lp,labels[torch.as_tensor(indices,device='cuda')]);loss.backward()
    for parameter in net.parameters():
     assert parameter.grad is not None
     finite.logical_and_(torch.isfinite(parameter.grad).all())
    opt.step();loss_total.add_(loss.detach().double()*len(indices));n_total+=len(indices)
    if stopped():checkpoint(out/'mid_epoch.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order=order,next_position=nextpos,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins));return
   assert bool(finite.item()),'Nonfinite gradient: reject epoch, preserve prior valid checkpoint'
   loss_total=float(loss_total.item())
   p=predict(net,x,'val');stats=m.a2.val_stats(x.data['val'],p)
   if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
    best=dict(domain=domain,arm=ARM,layer=layer,epoch=epoch,metrics=stats);checkpoint(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()});np.savez_compressed(out/'val.npz',probability=p,position_id=x.data['val'].keys,y=x.data['val'].y,c=x.data['val'].c)
   checkpoint(out/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins))
   if (out/'mid_epoch.pt').exists():(out/'mid_epoch.pt').unlink()
   write(out/'PROGRESS.json',dict(epoch=epoch,metrics=stats,train_CE=loss_total/n_total,seconds=time.time()-t,host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu_peak=torch.cuda.max_memory_reserved(),time=time.time()));print('EPOCH',domain,layer,epoch,stats,flush=True)
   if epoch-best['epoch']>=10:break
  write(out/'DONE.json',dict(best,trained_epochs=epoch,checkpoint_sha256=sha(out/'best.pt'),val_prediction_sha256=sha(out/'val.npz')))
def finalize(domain):
 out=ROOT/domain/ARM
 with (out/'.test.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'TEST_COMPLETE.json').exists():return
  candidates=[rd(out/f'layer_{i:02d}/DONE.json') for i in range(1,65)];selected=max(candidates,key=lambda r:m.a2.rank(r['metrics']));leaf=out/f"layer_{selected['layer']:02d}";assert sha(leaf/'best.pt')==selected['checkpoint_sha256'];write(out/'FROZEN.json',selected)
  with np.load(leaf/'val.npz',allow_pickle=False) as z:thresholds=[m.stream.select_threshold(y,s) for y,s in [(z['y'],z['probability'][:,0]),(z['c'],z['probability'][:,:2].sum(1))]]
  x=Inputs(domain,selected['layer'],['test']);d=x.data['test'];net=model().cuda();net.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True));assert not (out/'TEST_STARTED.json').exists(),'Never replay started TEST';write(out/'TEST_STARTED.json',dict(selection=selected,time=time.time()));p=predict(net,x,'test');np.savez_compressed(out/'test.npz',position_id=d.keys,y=d.y,c=d.c,step=p[:,0],prefix=p[:,:2].sum(1),probability=p)
  metrics={k:m.stream.evaluate_metrics(y,s,thresholds[i]) for i,(k,y,s) in enumerate([('step',d.y,p[:,0]),('prefix',d.c,p[:,:2].sum(1))])};write(out/'TEST_COMPLETE.json',dict(status='FROZEN_TEST_SAVED_PENDING_INDEPENDENT_ACCEPTANCE',metrics=metrics,selection=selected,prediction_sha256=sha(out/'test.npz')))
if __name__=='__main__':
 action=sys.argv[1]
 if action=='gate':gate()
 elif action=='fit':
  for size in [256,512]:
   BATCH=size;ARM='FixedExponentialBlocks'+str(size);fit(sys.argv[2],int(sys.argv[3]))
 elif action=='finalize':
  BATCH=int(sys.argv[3]);ARM='FixedExponentialBlocks'+str(BATCH);finalize(sys.argv[2])
