"""Original Streaming with the same first-error-inclusive cohort in every split."""
import os,sys,json,time,hashlib,fcntl,importlib.util,gc,random
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206')
REF=Path('/workspace/streaming_hd/ours/correction_readout_raw_probe_seed43_20261206')
spec=importlib.util.spec_from_file_location('raw_post_reader',REF/'worker.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)
m=raw.m;stream=m.stream;native_choose=stream.choose
spec=importlib.util.spec_from_file_location('bank_reader',HERE/'bank_reader.py');bank=importlib.util.module_from_spec(spec);spec.loader.exec_module(bank)
raw.HERE=HERE;m.HERE=HERE;bank.HERE=HERE;m.old_data=bank.load

def rd(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False));q.replace(p)
def stopped():return time.time()>=rd(ROOT/'BUDGET.json')['deadline']-30 or (ROOT/'STOP').exists()

def cohort(row):
 ids=row['retained_original_step_ids'];ys=row['step_hallucination'];cs=row['prefix_hallucination']
 assert len(ids)==len(ys)==len(cs) and ids==sorted(set(ids))
 first=next((j for j,y in enumerate(ys)if y==1),None)
 if first is None:return None
 assert all(y<=c for y,c in zip(ys,cs))
 return dict(row,retained_original_step_ids=ids[first:],step_hallucination=ys[first:],prefix_hallucination=cs[first:])

def rows(domain,part):return [v for r in rd(HERE/'SPLIT.json')['domains'][domain]['records']if r['split']==part and (v:=cohort(r))is not None]
def keys(rs):return np.asarray([r['sample_id']+':'+str(i)for r in rs for i in r['retained_original_step_ids']])
def labels(rs,level):return np.asarray([v for r in rs for v in r[level+'_hallucination']],dtype=np.int64)
def events(domain,part):return [(r['sample_id'],i,y)for r in rows(domain,part)for i,y in zip(r['retained_original_step_ids'],r['step_hallucination'])]
raw.events=events

def prepare(domain,layer,parts):
 leaf=ROOT/'features'/domain/f'layer_{layer:02d}';leaf.mkdir(parents=True,exist_ok=True)
 with (leaf/'.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  missing=[p for p in parts if not(leaf/(p+'.READY.json')).exists()]
  if missing and domain=='Science':
   import science_pool
   science_pool.build(sys.modules[__name__],domain,layer,missing,leaf)
   return leaf
  if missing:
   bank.ALLOWED=set(missing)
   data,proof=raw.inputs(domain,missing,layer)
   for part,d in data.items():
    rs=rows(domain,part);assert np.array_equal(d['keys'],keys(rs)) and np.array_equal(d['y'],labels(rs,'step'))
    pins={}
    for kind in ['e','c']:
     p=leaf/(part+'.'+kind+'.npy');q=p.with_suffix('.pending')
     with q.open('wb')as f:np.save(f,d[kind],allow_pickle=False)
     q.replace(p);pins[kind]=dict(bytes=p.stat().st_size,SHA256=sha(p),shape=list(d[kind].shape))
    save(leaf/(part+'.READY.json'),dict(split_SHA256=sha(HERE/'SPLIT.json'),positions_SHA256=hashlib.sha256(json.dumps(d['keys'].tolist()).encode()).hexdigest(),positions=len(d['keys']),files=pins,source_pins=proof,full_causal_history=True,mask='first confirmed Step1 inclusive and all later valid positions'))
   del data;gc.collect()
 return leaf

def tensor(domain,part,layer,kind,device='cuda'):
 leaf=prepare(domain,layer,[part]);pin=rd(leaf/(part+'.READY.json'));assert pin['split_SHA256']==sha(HERE/'SPLIT.json')
 p=leaf/(part+'.'+kind+'.npy');a=np.load(p,mmap_mode='r',allow_pickle=False);assert p.stat().st_size==pin['files'][kind]['bytes'] and list(a.shape)==pin['files'][kind]['shape']
 assert a.dtype==np.float32 and a.shape==(len(keys(rows(domain,part))),5120)
 # The persisted cache was hashed at creation; consumers retain immutable identity.
 return F.normalize(torch.as_tensor(np.array(a,copy=True),device=device),dim=1)

def matrix(_root,rs,kind,layer,device):
 d,p=rs[0]['_domain'],rs[0]['split'];assert keys(rs).tolist()==keys(rows(d,p)).tolist()
 return tensor(d,p,layer,'e'if kind=='local_exp'else'c',device)
stream.matrix=matrix

def gate():
 r=dict(sample_id='synthetic',retained_original_step_ids=list(range(7)),step_hallucination=[0,0,1,0,0,1,0],prefix_hallucination=[0,0,1,1,0,1,0])
 a=cohort(r);assert a['retained_original_step_ids']==[2,3,4,5,6] and a['step_hallucination']==[1,0,0,1,0] and a['prefix_hallucination']==[1,1,0,1,0]
 assert cohort(dict(r,step_hallucination=[0]*7,prefix_hallucination=[0]*7))is None
 x=torch.randn(13,5120);torch.testing.assert_close(F.normalize(x,dim=1),x/x.norm(dim=1,keepdim=True),rtol=0,atol=0)
 logits=torch.randn(5,requires_grad=True);y=torch.tensor([1.,0,1,0,0]);alarm=torch.rand(5);lens=[2,3];w=torch.tensor([1.,30,1,1,30]);expected=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*w).mean()+120*(torch.relu(alarm-torch.sigmoid(logits)).square()*alarm.square()).mean();torch.testing.assert_close(stream.objectives(logits,y,alarm,lens),expected)
 save(ROOT/'reports/GATE.json',dict(status='PASS',mask_first_error_inclusive=True,recovered_and_recurrence_preserved=True,error_free_excluded=True,original_row_L2=True,original_prefix_objective=True,native_stream_SHA256=sha(Path(stream.__file__)),raw_loader_SHA256=sha(REF/'worker.py'),worker_SHA256=sha(__file__),no_model_replay=True))

def fit(domain,level,layer):
 out=ROOT/domain/level/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
 with(out/'.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if(out/'DONE.json').exists()or stopped():return
  if level=='prefix'and(out/'full_state.pt').exists():return resume_prefix(domain,layer,out)
  from state_snapshots import install
  install(out,rd(ROOT/'BUDGET.json')['deadline'])
  m.setup();prepare(domain,layer,['train','val'])
  rr={p:[dict(r,_domain=domain)for r in rows(domain,p)]for p in ['train','val']};assert not{r['sample_id']for r in rr['train']}&{r['sample_id']for r in rr['val']}
  best=[None];original_metrics=stream.metrics
  def observed(y,scores,threshold):
   v=original_metrics(y,scores,threshold);rank=(v['AUROC'],v['AP'])
   if best[0]is None or rank>best[0]:
    best[0]=rank;np.savez_compressed(out/'selected_val.npz',position_id=keys(rr['val']),y=y,scores=scores)
   save(out/'PROGRESS.json',dict(best_VAL=best[0],last_VAL=rank,time=time.time()))
   return v
  stream.metrics=observed
  def collect(candidates):
   save(out/'observed_candidates.json',candidates);rank=max((v['AUROC'],v['AP'])for v in candidates);ties=[dict(v,checkpoint_sha256=sha(out/v['path']))for v in candidates if(v['AUROC'],v['AP'])==rank]
   return dict(ties[0],tied_candidates=ties)
  stream.choose=collect
  from types import SimpleNamespace
  args=SimpleNamespace(device='cuda',features='unused');config=dict(width=5120,candidate_layers=[layer])
  if level=='step':selected=stream.fit_step(rr,config,args,out)
  else:
   frozen=rd(ROOT/domain/'step/FROZEN.json');teacher=dict(frozen,path=str(ROOT/domain/'step'/frozen['path']));selected=stream.fit_prefix(rr,config,args,out,teacher)
  save(out/'DONE.json',dict(selected,domain=domain,level=level,position_count=dict(train=len(keys(rr['train'])),val=len(keys(rr['val']))),split_SHA256=sha(HERE/'SPLIT.json'),native_source_SHA256=sha(Path(stream.__file__)),val_prediction_SHA256=sha(out/'selected_val.npz')))

def resume_prefix(domain,layer,out):
 """Continue the original Prefix loop from a persisted optimizer boundary."""
 m.setup();path=out/'full_state.pt';origin_sha=sha(path);state=torch.load(path,map_location='cpu',weights_only=False)
 assert state['native_function']=='fit_prefix'and state['layer']==layer
 stage=state['stage'];assert stage in['PREFIX_LBFGS_COMPLETE','PREFIX_ADAMW_BATCH_COMPLETE','PREFIX_EPOCH_VALIDATED']
 archive=out/'continuation_inputs';archive.mkdir(exist_ok=True);copy=archive/(origin_sha+'.pt')
 if not copy.exists():
  import shutil
  shutil.copyfile(path,copy);assert sha(copy)==origin_sha
 rr={p:rows(domain,p)for p in ['train','val']};tr=rr['train'];va=rr['val'];lengths=[len(r['retained_original_step_ids'])for r in tr];offsets=np.r_[0,np.cumsum(lengths)];y=torch.as_tensor(labels(tr,'prefix'),dtype=torch.float32,device='cuda');vy=labels(va,'prefix')
 x=tensor(domain,'train',layer,'c');vx=tensor(domain,'val',layer,'c');frozen=rd(ROOT/domain/'step/FROZEN.json');teacher_path=ROOT/domain/'step'/frozen['path'];assert sha(teacher_path)==frozen['checkpoint_sha256']
 teacher=torch.nn.Linear(5120,1,device='cuda');teacher.load_state_dict(torch.load(teacher_path,map_location='cuda',weights_only=True));teacher.requires_grad_(False);local=tensor(domain,'train',frozen['layer'],'e')
 net=torch.nn.Linear(5120,1).cuda();net.load_state_dict(state['model']);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
 if stage!='PREFIX_LBFGS_COMPLETE':
  opt.load_state_dict(state['optimizer']);g=opt.param_groups[0];assert g['lr']==.001 and g['weight_decay']==.01 and g['betas']==(.9,.999)and g['eps']==1e-8
 torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
 candidates=state['candidates'];best=max([(v['AUROC'],v['AP'])for v in candidates],default=None)
 if stage=='PREFIX_LBFGS_COMPLETE':first=1;resume_order=None;resume_begin=0
 elif stage=='PREFIX_EPOCH_VALIDATED':first=state['epoch']+1;resume_order=None;resume_begin=0
 else:first=state['epoch'];resume_order=state['trajectory_order'];resume_begin=state['next_batch_begin'];assert sorted(resume_order)==list(range(len(tr)))and resume_begin%64==0
 def persist(epoch,order,next_begin,validated=False):
  snapshot=dict(model=net.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),native_function='fit_prefix',layer=layer,epoch=epoch,trajectory_order=order,next_batch_begin=next_begin,candidates=candidates,stage='PREFIX_EPOCH_VALIDATED'if validated else'PREFIX_ADAMW_BATCH_COMPLETE',time=time.time(),source_continuation_SHA256=origin_sha,teacher_checkpoint_SHA256=frozen['checkpoint_sha256'])
  q=path.with_suffix('.continuing');torch.save(snapshot,q);q.replace(path)
 for epoch in range(first,21):
  if epoch==first and resume_order is not None:order=resume_order;begin0=resume_begin
  else:order=list(range(len(tr)));random.shuffle(order);begin0=0
  net.train()
  for begin in range(begin0,len(order),64):
   batch=order[begin:begin+64];indices=np.concatenate([np.arange(offsets[k],offsets[k+1])for k in batch]);ix=torch.as_tensor(indices,device='cuda')
   with torch.no_grad():alarm=torch.sigmoid(teacher(local[ix])).flatten()
   opt.zero_grad();loss=stream.objectives(net(x[ix]).flatten(),y[ix],alarm,[lengths[k]for k in batch]);loss.backward();opt.step();persist(epoch,order,begin+64)
   if stopped():return
  scores=stream.probabilities(net,vx);metrics=stream.metrics(vy,scores,.5);rank=(metrics['AUROC'],metrics['AP']);name=f'prefix_layer_{layer}_epoch_{epoch}.pt';torch.save({k:v.detach().cpu().clone()for k,v in net.state_dict().items()},out/name)
  if best is None or rank>best:best=rank;np.savez_compressed(out/'selected_val.npz',position_id=keys(va),y=vy,scores=scores)
  candidates.append(dict(layer=layer,weight=epoch,AUROC=metrics['AUROC'],AP=metrics['AP'],path=name));persist(epoch,order,len(order),validated=True);save(out/'PROGRESS.json',dict(epoch=epoch,best_VAL=best,time=time.time(),full_state_continuation=True))
 assert len(candidates)==20 and[c['weight']for c in candidates]==list(range(1,21))
 save(out/'observed_candidates.json',candidates);save(out/'prefix_candidates.json',candidates);rank=max((v['AUROC'],v['AP'])for v in candidates);ties=[dict(v,checkpoint_sha256=sha(out/v['path']))for v in candidates if(v['AUROC'],v['AP'])==rank]
 save(out/'DONE.json',dict(ties[0],tied_candidates=ties,domain=domain,level='prefix',position_count=dict(train=len(keys(tr)),val=len(keys(va))),split_SHA256=sha(HERE/'SPLIT.json'),native_source_SHA256=sha(Path(stream.__file__)),val_prediction_SHA256=sha(out/'selected_val.npz'),full_state_continuation_input_SHA256=origin_sha,original_20_epoch_protocol_preserved=True))

def freeze(domain,level):
 base=ROOT/domain/level
 with(base/'.freeze.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if(base/'FROZEN.json').exists():return
  candidates=[]
  for layer in range(1,65):
   done=rd(base/f'layer_{layer:02d}/DONE.json')
   for v in done['tied_candidates']:candidates.append(dict(v,path=f'layer_{layer:02d}/'+v['path']))
  selected=native_choose(candidates);assert sha(base/selected['path'])==selected['checkpoint_sha256'];save(base/'FROZEN.json',dict(selected,split_SHA256=sha(HERE/'SPLIT.json'),selection='masked VAL AUROC then AP; original exact tie guard'))

def finalize(domain,level):
 base=ROOT/domain/level
 with(base/'.test.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if(base/'TEST_COMPLETE.json').exists():return
  frozen=rd(base/'FROZEN.json');leaf=base/Path(frozen['path']).parent
  with np.load(leaf/'selected_val.npz',allow_pickle=False)as z:
   vy=z['y'];vp=z['scores'];assert z['position_id'].tolist()==keys(rows(domain,'val')).tolist()
  threshold=stream.select_threshold(vy,vp);checkpoint=base/frozen['path'];assert sha(checkpoint)==frozen['checkpoint_sha256']
  assert not(base/'TEST_STARTED.json').exists(),'Never replay an already started TEST'
  rs=rows(domain,'test');x=tensor(domain,'test',frozen['layer'],'e'if level=='step'else'c');net=torch.nn.Linear(5120,1,device='cuda');net.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True));net.eval()
  save(base/'TEST_STARTED.json',dict(time=time.time(),selection=frozen,threshold=threshold))
  scores=stream.probabilities(net,x);y=labels(rs,level);np.savez_compressed(base/'test.npz',position_id=keys(rs),y=y,scores=scores,step=labels(rs,'step'),prefix=labels(rs,'prefix'))
  save(base/'TEST_COMPLETE.json',dict(domain=domain,level=level,selection=frozen,threshold=threshold,metrics=stream.evaluate_metrics(y,scores,threshold),prediction_SHA256=sha(base/'test.npz'),TEST_calls=1,mask='first Step1 inclusive and all subsequent valid positions'))

if __name__=='__main__':
 action=sys.argv[1]
 if action=='gate':gate()
 elif action=='fit':fit(sys.argv[2],sys.argv[3],int(sys.argv[4]))
 elif action=='freeze':freeze(sys.argv[2],sys.argv[3])
 elif action=='finalize':finalize(sys.argv[2],sys.argv[3])
