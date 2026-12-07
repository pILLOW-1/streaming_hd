"""ReProbe Step adaptation; unchanged fixed Prefix, trajectory batches and CE3."""
import os,sys,json,time,hashlib,fcntl,random,resource,importlib.util,copy
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from inputs_direct import Inputs,m,HERE,sha,rd
from reader import Detector,gate as model_gate
ROOT=Path('/workspace/qwen_relation/results/reprobe_step_fixed_prefix_trajectory_seed43_20261207');ARM='ReProbeStepFixedPrefixTrajectory'
REF=Path('/workspace/qwen_relation/results/a2_without_error_memory_20261130/code');sys.path.insert(0,str(REF));spec=importlib.util.spec_from_file_location('reprobe_fixed_control',REF/'worker.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)

def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def checkpoint(p,v):q=p.with_suffix('.pending');torch.save(v,q);q.replace(p)
_DEADLINE=None;_STOP_CHECK=0.;_STOP=False
def stopped():
 global _DEADLINE,_STOP_CHECK,_STOP
 now=time.time()
 if _DEADLINE is None:_DEADLINE=rd(ROOT/'BUDGET.json')['deadline']
 if now>=_DEADLINE-45:return True
 if now-_STOP_CHECK>=1:_STOP=(ROOT/'STOP').exists();_STOP_CHECK=now
 return _STOP
class StableDetector(Detector):
 def step_logits(self,tokens,lengths):
  with torch.autocast('cuda',enabled=False):return super().step_logits(tokens.float(),lengths)
def model():return StableDetector(ref.original.NoMemoryHeads(5120))
def batches(records,rng,order=None,start=0):
 order=rng.permutation(len(records)).tolist()if order is None else order;offsets=np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in records])];i=start
 while i<len(order):
  ids=[];n=0
  while i<len(order)and(n<256 or not ids):
   k=order[i];ids.append(np.arange(offsets[k],offsets[k+1]));n+=offsets[k+1]-offsets[k];i+=1
  yield np.concatenate(ids),order,i
@torch.inference_mode()
def predict(net,x,part):
 net.eval();n=len(x.data[part].y);out=np.empty((n,3),np.float32)
 for indices in x.microbatches(part,range(n)):out[indices]=x.forward(net,part,indices).exp().cpu().numpy()
 return out
def gate():
 m.setup();torch.manual_seed(42);baseline=ref.original.NoMemoryHeads(5120).cuda();v=model_gate(baseline)
 torch.manual_seed(42);net=model();torch.manual_seed(42);base=ref.original.NoMemoryHeads(5120)
 assert torch.equal(net.conditional_prefix.weight,base.conditional_prefix.weight)and torch.equal(net.conditional_prefix.bias,base.conditional_prefix.bias)
 assert net.projection.out_features==512 and net.encoder.self_attn.num_heads==16 and net.encoder.linear1.out_features==2048
 rows=[dict(retained_original_step_ids=list(range(n)))for n in[80,120,100,301,2]];groups=list(batches(rows,np.random.default_rng(42),order=list(range(5))));assert[len(x[0])for x in groups]==[300,301,2]and np.array_equal(np.concatenate([x[0]for x in groups]),np.arange(603))
 v.update(parameters=sum(p.numel()for p in net.parameters()),whole_trajectory_batches=True,complete_unique_epoch=True,Step_shape_512_1_16=True,Prefix_FP32=True,worker_SHA256=sha(__file__),model_SHA256=sha(HERE/'reader.py'),inputs_SHA256=sha(HERE/'inputs_direct.py'),split_SHA256=sha(HERE/'SPLIT.json'))
 write(ROOT/'reports/MODEL_BATCH_GATE.json',v);print(json.dumps(v),flush=True)
def profile():
 plan=rd(HERE/'SPLIT.json');out={}
 for domain in ['Logic','Factuality','Science']:
  wanted={r['sample_id']:r for r in plan['domains'][domain]['records']};lengths={}
  if domain=='Science':
   for row in wanted.values():lengths[row['sample_id']]=row['all_spans'][max(row['retained_original_step_ids'])][1]-row['origin']
  else:
   for part in ['train','val','test']:
    old=m.old_data(domain,part)
    for offset,origin,spans,history,slots,steps in old.history:
     sid=str(old.keys[slots.start]).rsplit(':',1)[0];lengths[sid]=spans[max(steps)][1]-origin
  tokens=sum(lengths[sid]for sid,r in wanted.items()if r['split']in['train','val']);positions=sum(len(r['retained_original_step_ids'])for r in wanted.values()if r['split']in['train','val'])
  out[domain]=dict(train_val_tokens=tokens,train_val_positions=positions,copy_bytes=tokens*5120*2,prefix_bytes=positions*5120*4,initial_host_reserve_bytes=8*2**30,initial_gpu_reserve_bytes=12*2**30)
 write(ROOT/'reports/SOURCE_PROFILE.json',out);print(json.dumps(out),flush=True)
def fit(domain,layer):
 out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
 with(out/'.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if(out/'DONE.json').exists()or stopped():return
  t=time.time();x=Inputs(domain,layer,['train','val']);train=x.data['train'];assert not set(train.group)&set(x.data['val'].group)
  pins=dict(split=sha(HERE/'SPLIT.json'),worker=sha(__file__),model=sha(HERE/'reader.py'),inputs=sha(HERE/'inputs_direct.py'),config=sha(HERE/'config.json'),sources=x.proof);write(out/'INPUT_PINS.json',pins)
  m.setup();torch.manual_seed(42);random.seed(42);np.random.seed(42);rng=np.random.default_rng(42);net=model().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001);best=None;epoch0=0;mid=(out/'mid_epoch.pt').exists();resume=out/('mid_epoch.pt'if mid else'resume.pt')
  if resume.exists():
   state=torch.load(resume,map_location='cpu',weights_only=False);oldpins=rd(out/'BF16_VALID_INPUT_PINS.json');assert domain=='Logic'and layer==49 and state['epoch']==15 and state['pins']==oldpins;assert {k:v for k,v in pins.items()if k!='worker'}=={k:v for k,v in oldpins.items()if k!='worker'};write(out/'NUMERIC_RECOVERY.json',dict(from_epoch=15,failed_BF16_epoch=16,precision='FP32 Step after valid full-state resume',original_pins=oldpins,new_pins=pins,source_SHA256=sha(__file__),test_replays=0));net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);best=state['best'];epoch0=state['epoch']-int(mid);rng.bit_generator.state=state['order_rng'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
  labels=torch.as_tensor(np.where(train.y,0,np.where(train.c,1,2)),device='cuda',dtype=torch.long);print('FIT_READY',domain,layer,'load_seconds',time.time()-t,flush=True);write(out/'INPUT_READY.json',dict(seconds=time.time()-t,copy_bytes=x.copy_bytes,time=time.time()))
  for epoch in range(epoch0+1,101):
   if stopped():return
   net.train();clock=time.time();kwargs=dict(order=state['order'],start=state['next_position'])if mid else{};mid=False;loss_sum=torch.zeros((),device='cuda',dtype=torch.float64);finite=torch.ones((),device='cuda',dtype=torch.bool);count=0;updates=0
   for ids,order,nextpos in batches(train.records,rng,**kwargs):
    opt.zero_grad(set_to_none=True)
    for indices in x.microbatches('train',ids):
     lp=x.forward(net,'train',indices);nll=torch.nn.functional.nll_loss(lp,labels[torch.as_tensor(indices,device='cuda')],reduction='sum');loss=nll/len(ids);loss.backward();loss_sum.add_(nll.detach().double())
    for p in net.parameters():
     assert p.grad is not None;finite.logical_and_(torch.isfinite(p.grad).all())
    opt.step();count+=len(ids);updates+=1
    if updates==1:write(out/'FIRST_UPDATE.json',dict(epoch=epoch,seconds=time.time()-clock,positions=len(ids),gpu_peak=torch.cuda.max_memory_reserved(),host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,time=time.time()))
    if stopped():
     checkpoint(out/'mid_epoch.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order=order,next_position=nextpos,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins));return
   assert bool(finite.item()),'Nonfinite gradients; preserve prior valid checkpoint'
   probability=predict(net,x,'val');stats=m.a2.val_stats(x.data['val'],probability)
   if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
    best=dict(domain=domain,arm=ARM,layer=layer,epoch=epoch,metrics=stats);checkpoint(out/'best.pt',{k:v.detach().cpu().clone()for k,v in net.state_dict().items()});np.savez_compressed(out/'val.npz',probability=probability,position_id=x.data['val'].keys,y=x.data['val'].y,c=x.data['val'].c)
   checkpoint(out/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins))
   if(out/'mid_epoch.pt').exists():(out/'mid_epoch.pt').unlink()
   write(out/'PROGRESS.json',dict(epoch=epoch,metrics=stats,train_CE=float(loss_sum.item())/count,seconds=time.time()-clock,host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu_peak=torch.cuda.max_memory_reserved(),time=time.time()));print('EPOCH',domain,layer,epoch,time.time()-clock,stats,flush=True)
   if epoch-best['epoch']>=10:break
  write(out/'DONE.json',dict(best,trained_epochs=epoch,checkpoint_sha256=sha(out/'best.pt'),val_prediction_sha256=sha(out/'val.npz')));x.cleanup()
def finalize(domain):
 out=ROOT/domain/ARM
 with(out/'.test.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if(out/'TEST_COMPLETE.json').exists():return
  rows=[rd(out/f'layer_{l:02d}/DONE.json')for l in range(1,65)];selected=max(rows,key=lambda v:m.a2.rank(v['metrics']));leaf=out/f"layer_{selected['layer']:02d}";assert sha(leaf/'best.pt')==selected['checkpoint_sha256'];write(out/'FROZEN.json',selected)
  with np.load(leaf/'val.npz',allow_pickle=False)as z:thresholds=[m.stream.select_threshold(y,s)for y,s in[(z['y'],z['probability'][:,0]),(z['c'],z['probability'][:,:2].sum(1))]]
  x=Inputs(domain,selected['layer'],['test']);d=x.data['test'];m.setup();net=model().cuda();net.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True));assert not(out/'TEST_STARTED.json').exists(),'Never replay started TEST';write(out/'TEST_STARTED.json',dict(selection=selected,time=time.time()));p=predict(net,x,'test');np.savez_compressed(out/'test.npz',position_id=d.keys,y=d.y,c=d.c,step=p[:,0],prefix=p[:,:2].sum(1),probability=p)
  metrics={k:m.stream.evaluate_metrics(y,s,thresholds[i])for i,(k,y,s)in enumerate([('step',d.y,p[:,0]),('prefix',d.c,p[:,:2].sum(1))])};write(out/'TEST_COMPLETE.json',dict(status='FROZEN_TEST_SAVED_PENDING_INDEPENDENT_ACCEPTANCE',metrics=metrics,selection=selected,prediction_sha256=sha(out/'test.npz')));x.cleanup()
if __name__=='__main__':
 action=sys.argv[1]
 if action=='gate':gate()
 elif action=='profile':profile()
 elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
 elif action=='finalize':finalize(sys.argv[2])
