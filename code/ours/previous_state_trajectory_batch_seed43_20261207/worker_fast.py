"""Fixed exponential remains unchanged; only complete-trajectory batches differ."""
import os,sys,json,time,hashlib,fcntl,random,importlib.util,resource
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/previous_state_trajectory_batch_seed43_20261207');BATCH=256;ARM='PreviousStateTrajectoryBatch';SHARED_INPUTS={}
REF=Path('/workspace/qwen_relation/results/a2_without_error_memory_20261130/code')
sys.path.insert(0,str(REF));spec=importlib.util.spec_from_file_location('fixed_reference',REF/'worker.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
m=ref.m;m.HERE=HERE;m.SCRATCH=Path('/tmp/previous_state_trajectory_batch_seed43_20261207')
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

import previous_fast_reference as previous
previous.m.HERE=HERE
m=previous.m
m.SCRATCH=Path('/tmp/previous_state_trajectory_batch_seed43_20261207')

def model():return previous.Heads(5120)

def batches(records,rng,order=None,start=0):
 order=rng.permutation(len(records)).tolist() if order is None else order
 offsets=np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in records])]
 i=start
 while i<len(order):
  parts=[];n=0
  while i<len(order) and (n<256 or not parts):
   k=order[i];parts.append(np.arange(offsets[k],offsets[k+1]));n+=offsets[k+1]-offsets[k];i+=1
  yield np.concatenate(parts),order,i

class Inputs:
 def __init__(self,domain,layer,parts):
  self.proof=[];self.values={};self.spans={}
  if domain!='Science':
   self.data,self.values,self.proof=previous.features(domain,parts,layer)
  else:
   self.data={p:m.Dataset(domain,p)for p in parts}
   base=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203')
   mf=rd(base/'SCIENCE_MANIFEST.json');close=rd(base/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
   from source_cache import get_cache
   from direct_io import read_visible
   identities=get_cache(sha(base/'SCIENCE_MANIFEST.json'));pins={r['sample_id']:r for r in mf['files']};source=Path(close['destination'])
   self.proof=[dict(manifest_sha256=sha(base/'SCIENCE_MANIFEST.json'),copy_sha256=sha(base/'COPY_ACCEPTANCE.json'),originals_retained=True)]
   def row_pool(row):
    pin=pins[row['sample_id']];p=source/pin['relative_path'];st=p.stat();v=identities[pin['sample_id']]['verified']
    assert v['status']=='verified'and v['SHA256']==pin['SHA256']and[st.st_size,st.st_mtime_ns,st.st_ino]==v['signature'][:3]
    assert row['native_input_SHA256']==pin['native_input_SHA256']
    spans=row['all_spans'];ids=row['retained_original_step_ids'];length=spans[-1][1]-row['origin']
    visible=read_visible(p,identities[pin['sample_id']]['data_offset'],pin['shape'],layer,length);assert np.isfinite(visible).all()
    values=pools(visible,spans,row['origin'],('step_exp','prefix_exp'))
    if ids!=list(range(len(spans))):
     retained=pools(visible,[spans[i]for i in ids],row['origin'],('prefix_exp',))['prefix_exp'];values['prefix_exp'][ids]=retained
    return values['step_exp'],values['prefix_exp']
   from concurrent.futures import ThreadPoolExecutor
   for part,d in self.data.items():
    with ThreadPoolExecutor(max_workers=2)as pool:rows=list(pool.map(row_pool,d.records))
    es=[];cs=[];positions=[];starts=[];lengths=[];cursor=0
    for row,(e,c)in zip(d.records,rows):
     starts.append(cursor);lengths.append(len(e));positions.extend((np.asarray(row['retained_original_step_ids'])+cursor).tolist());es.append(e);cs.append(c);cursor+=len(e)
    gpu=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.long)
    self.values[part]=(torch.from_numpy(np.concatenate(es)).cuda(),torch.from_numpy(np.concatenate(cs)).cuda(),gpu(positions),gpu(starts),gpu(lengths))
    print('POOLED',domain,layer,part,'retained',len(d.y),'all_steps',cursor,flush=True)
  for part,d in self.data.items():
   x=self.values[part];starts=x[3].cpu().numpy();lengths=x[4].cpu().numpy();self.spans[part]=(starts,lengths,np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in d.records])])
 def forward(self,net,part,indices=None):
  x=self.values[part]
  if indices is None:return net.forward_positions(x)
  starts,lengths,retained=self.spans[part];indices=np.asarray(indices)
  # A batch consists solely of complete trajectories. Build each history once.
  rows=np.searchsorted(retained[1:],indices,side='right');ordered=list(dict.fromkeys(rows.tolist()))
  allids=[];localpos=[];localstarts=[];locallengths=[];cursor=0
  for k in ordered:
   assert np.array_equal(indices[rows==k],np.arange(retained[k],retained[k+1]))
   n=int(lengths[k]);allids.extend(range(int(starts[k]),int(starts[k])+n));localstarts.append(cursor);locallengths.append(n)
   localpos.extend((np.asarray(self.data[part].records[k]['retained_original_step_ids'])+cursor).tolist());cursor+=n
  gpu=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.long)
  ids=gpu(allids);bx=(x[0][ids],x[1][ids],gpu(localpos),gpu(localstarts),gpu(locallengths))
  return net.forward_positions(bx)

@torch.inference_mode()
def predict(net,x,part):
 net.eval();return x.forward(net,part).exp().cpu().numpy()

def gate():
 previous.ROOT=ROOT;previous.HERE=HERE;previous.gate()
 m.setup();torch.manual_seed(42);net=model().cuda()
 assert sum(p.numel()for p in net.parameters())==15363
 rows=[dict(retained_original_step_ids=list(range(n)))for n in[80,120,100,301,2]]
 groups=list(batches(rows,np.random.default_rng(42),order=list(range(5))))
 assert[len(v[0])for v in groups]==[300,301,2]
 assert np.array_equal(np.concatenate([v[0]for v in groups]),np.arange(603))
 for j,(_,order,end)in enumerate(groups):
  rest=list(batches(rows,np.random.default_rng(42),order=order,start=end))
  assert np.array_equal(np.concatenate([v[0]for v in rest])if rest else np.array([],int),np.concatenate([g[0]for g in groups[j+1:]])if j+1<len(groups)else np.array([],int))
 # Compare grouped-history forward and gradients with the original full rollout.
 lengths=[4,6,3];starts=[0,4,10];steps=[[0,2,3],[0,1,3,5],[1,2]];positions=np.concatenate([np.asarray(v)+s for v,s in zip(steps,starts)])
 e=torch.randn(13,5120,device='cuda');c=torch.randn_like(e);gpu=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.long)
 x=(e,c,gpu(positions),gpu(starts),gpu(lengths));obj=Inputs.__new__(Inputs);obj.values={'train':x};obj.spans={'train':(np.asarray(starts),np.asarray(lengths),np.r_[0,np.cumsum([len(v)for v in steps])])}
 from types import SimpleNamespace
 obj.data={'train':SimpleNamespace(records=[dict(retained_original_step_ids=v)for v in steps])}
 with torch.no_grad():net.continuation.weight.add_(.01)
 ix=np.r_[np.arange(3,7),np.arange(0,3)];a=obj.forward(net,'train',ix);b=net.forward_positions(x,gpu(ix))
 torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
 ga=torch.autograd.grad(a.sum(),tuple(net.parameters()));gb=torch.autograd.grad(b.sum(),tuple(net.parameters()))
 for u,v in zip(ga,gb):torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-5)
 assert not net.gates(x).requires_grad
 write(ROOT/'reports/MODEL_BATCH_GATE.json',dict(status='PASS',parameters=15363,original_model_gate=True,whole_trajectory_overflow=True,complete_unique_epoch=True,resume_pointer_exact=True,batch_local_history_forward_gradient_equal=True,all_original_steps=True,previous_state_detached=True,first_gate_zero=True,original_reference_SHA256=sha(HERE/'previous_reference.py')))

def fit(domain,layer):
 out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'DONE.json').exists() or stopped():return
  t=time.time();x=SHARED_INPUTS.get((domain,layer))
  if x is None:x=Inputs(domain,layer,['train','val']);SHARED_INPUTS[(domain,layer)]=x
  train=x.data['train'];assert not set(train.group)&set(x.data['val'].group)
  pins=dict(batch_positions=BATCH,split=sha(HERE/'SPLIT.json'),worker=sha(__file__),config=sha(HERE/'config.json'),reference_model=sha(HERE/'previous_reference.py'),feature_equivalence=sha(HERE/'previous_fast_reference.py'),sources=x.proof);write(out/'INPUT_PINS.json',pins)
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
 elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
 elif action=='finalize':finalize(sys.argv[2])
