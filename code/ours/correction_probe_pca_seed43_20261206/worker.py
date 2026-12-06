"""Nine fixed raw-feature probes: TRAIN/VAL trajectories only, TEST forbidden."""
import os,sys,json,time,hashlib,importlib.util,fcntl,copy,resource
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
from monitored_lbfgs import make
from pca import fit_project,gate as pca_gate
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_probe_pca_seed43_20261206')
PARENT=Path('/workspace/streaming_hd/ours/correction_readout_raw_probe_seed43_20261206')
spec=importlib.util.spec_from_file_location('raw_input_reference',PARENT/'worker.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw);raw.HERE=HERE;raw.m.HERE=HERE
from trainval_reader import load as trainval_physical_reader
raw.m.old_data=trainval_physical_reader
def rd(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def ckpt(p,v):
 q=p.with_name(p.name+'.pending');torch.save(v,q);q.replace(p)
def cpu(v):
 if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
 if isinstance(v,dict):return {k:cpu(x)for k,x in v.items()}
 if isinstance(v,list):return [cpu(x)for x in v]
 if isinstance(v,tuple):return tuple(cpu(x)for x in v)
 return v
def equal(a,b):
 if isinstance(a,torch.Tensor):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k])for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
 return a==b
def gate():
 save(ROOT/'reports/PCA_GATE.json',pca_gate());plan=rd(HERE/'SPLIT.json');assert all(r['split']in ['train','val']for d in plan['domains'].values()for r in d['records'])
 expected={'Logic':[3479,1151],'Factuality':[5098,1672],'Science':[62558,19048]}
 for d in expected:assert [len(raw.events(d,p))for p in ['train','val']]==expected[d]
 Monitored=make(rd(HERE/'OPTIMIZER_REFERENCE.json'));torch.manual_seed(42)
 x=torch.randn(81,23,device='cuda');y=torch.randint(0,2,(81,),device='cuda').float();out=[];points=[]
 for typ in [torch.optim.LBFGS,Monitored]:
  model=torch.nn.Linear(23,1).cuda()
  with torch.no_grad():model.weight.zero_();model.bias.zero_()
  opt=typ(model.parameters(),lr=1,max_iter=100,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-9)
  def observe(i,loss,g,state,local):
   with torch.inference_mode():
    value=F.binary_cross_entropy_with_logits(model(x).flatten(),y)+.5*model.weight.square().sum()/len(y)
   assert abs(float(value)-loss)<1e-6;points.append(i)
  if typ is Monitored:opt._accepted_monitor=observe
  def closure():
   opt.zero_grad();loss=F.binary_cross_entropy_with_logits(model(x).flatten(),y)+.5*model.weight.square().sum()/len(y);loss.backward();return loss
  opt.step(closure);out.append((cpu(model.state_dict()),cpu(opt.state_dict())))
 assert equal(out[0],out[1]),'Monitoring must not alter parameters, history or evaluation count'
 assert points==list(range(1,len(points)+1))
 save(ROOT/'reports/OPTIMIZER_INPUT_GATE.json',dict(status='PASS',native_parameter_and_optimizer_state_bitwise=True,accepted_iterations=len(points),TRAIN_VAL_only=True,current_TEST_rows=0,normalization='NONE',torch_version=torch.__version__,native_step_AST=Monitored.reference_AST_SHA256,patch_SHA256=Monitored.monitoring_patch_SHA256,source_SHA256={p.name:sha(p)for p in [HERE/'worker.py',HERE/'monitored_lbfgs.py']}))
class Deadline(Exception):pass
def fit(domain,layer):
 tasks=[t for t in rd(HERE/'config.json')['tasks']if t['domain']==domain and t['layer']==layer];assert tasks
 leaf=ROOT/domain/f'layer_{layer:02d}';leaf.mkdir(parents=True,exist_ok=True)
 with (leaf/'.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (leaf/'DONE.json').exists():return
  begin=time.time();data,proof=raw.inputs(domain,['train','val'],layer)
  assert set(data)=={'train','val'}
  allowed={t['kind']for t in tasks}
  for part in data:
   for k in list(data[part]):
    if k not in allowed|{'keys','y'}:del data[part][k]
  assert not {k.rsplit(':',1)[0]for k in data['train']['keys']}&{k.rsplit(':',1)[0]for k in data['val']['keys']}
  save(leaf/'PHASE.json',dict(phase='FITTING',time=time.time(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,retained_input_bytes=sum(v.nbytes for p in data.values()for v in p.values()if isinstance(v,np.ndarray))))
  save(leaf/'INPUT_PINS.json',dict(split_SHA256=sha(HERE/'SPLIT.json'),parent_CPU_worker_SHA256=sha(PARENT/'worker.py'),sources=proof,parts=['train','val'],TEST=False))
  Monitored=make(rd(HERE/'OPTIMIZER_REFERENCE.json'));rows={};projections={}
  for task in tasks:
   kind=task['kind'];dim=task['dim'];folder=leaf/kind/('dim_'+str(dim));folder.mkdir(parents=True,exist_ok=True)
   if (folder/'DONE.json').exists():rows[kind+str(dim)]=rd(folder/'DONE.json');continue
   if kind not in projections:
    a=torch.from_numpy(data['train'][kind]).cuda();b=torch.from_numpy(data['val'][kind]).cuda()
    projected,projected_val,pin=fit_project(a,b,544,4,512,leaf/kind/'PCA.pt')
    pin.update(TRAIN_positions=len(a),VAL_positions=len(b),TRAIN_keys_SHA256=hashlib.sha256(json.dumps(data['train']['keys'].tolist()).encode()).hexdigest())
    save(leaf/kind/'PCA.json',pin);projections[kind]=(projected,projected_val,pin);del a,b
   a,b,pca_pin=projections[kind];x=a[:,:dim].contiguous();xv=b[:,:dim].contiguous();y=torch.from_numpy(data['train']['y']).float().cuda();yv=data['val']['y'];torch.manual_seed(42)
   model=torch.nn.Linear(dim,1).cuda()
   with torch.no_grad():model.weight.zero_();model.bias.zero_()
   opt=Monitored(model.parameters(),lr=1,max_iter=1000,max_eval=1250,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-9);points=[];start=time.time();last_ckpt=0
   def observe(i,loss=None,grad=None,state=None,local=None):
    nonlocal last_ckpt
    with torch.inference_mode():
     bce=float(F.binary_cross_entropy_with_logits(model(x).flatten(),y));reg=float(.5*model.weight.square().sum()/len(y));pv=model(xv).flatten().sigmoid().cpu().numpy()
    assert np.isfinite(pv).all() and np.isfinite(bce+reg)
    row=dict(iteration=int(i),TRAIN_BCE=bce,TRAIN_objective=bce+reg,VAL_AUROC=float(roc_auc_score(yv,pv)),VAL_AP=float(average_precision_score(yv,pv)),gradient_max_abs=None if grad is None else float(grad.abs().max()),function_evaluations=0 if state is None else state['func_evals'],elapsed_seconds=time.time()-start)
    points.append(row)
    if i%10==0:save(folder/'CURVE.json',dict(points=points,task=task,TEST=False))
    deadline=time.time()>rd(ROOT/'BUDGET.json')['deadline']-60 or (ROOT/'STOP').exists()
    if i and (i-last_ckpt>=50 or deadline):
     snapshot=cpu(opt.state_dict());snapstate=snapshot['state'].setdefault(0,{})
     if local:snapstate.update(cpu(local))
     ckpt(folder/'resume.pt',dict(model=cpu(model.state_dict()),optimizer=snapshot,points=points,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),task=task,accepted_iteration=int(i),TRAIN_VAL_only=True));last_ckpt=i
    if deadline:
     save(folder/'CURVE.json',dict(points=points,task=task,TEST=False));raise Deadline('Approved hour cap; saved accepted-update state')
   observe(0);opt._accepted_monitor=observe
   def closure():
    opt.zero_grad();loss=F.binary_cross_entropy_with_logits(model(x).flatten(),y)+.5*model.weight.square().sum()/len(y);assert torch.isfinite(loss);loss.backward();return loss
   try:opt.step(closure)
   except Deadline:save(folder/'PARTIAL.json',dict(task=task,iterations=points[-1]['iteration'],time=time.time(),TEST=False));return
   save(folder/'CURVE.json',dict(points=points,task=task,TEST=False));ckpt(folder/'final.pt',dict(model=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),task=task,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
   with torch.inference_mode():
    lv=model(xv).flatten();lt=model(x).flatten();pv=lv.sigmoid().cpu().numpy();pt=lt.sigmoid().cpu().numpy();logits={'train':lt.cpu().numpy(),'val':lv.cpu().numpy()}
   for part,pred in [('train',pt),('val',pv)]:np.savez_compressed(folder/(part+'.npz'),position_id=data[part]['keys'],y=data[part]['y'],score=pred,logit=logits[part])
   result=dict(task=task,PCA=pca_pin,accepted_updates=len(points)-1,optimizer_iterations=int(opt.state[model.weight]['n_iter']),function_evaluations=int(opt.state[model.weight]['func_evals']),stop_reason=getattr(opt,'stop_reason','native_return'),first=points[0],last=points[-1],best_VAL=max(points,key=lambda v:v['VAL_AUROC']),curve_SHA256=sha(folder/'CURVE.json'),checkpoint_SHA256=sha(folder/'final.pt'),source_SHA256=sha(HERE/'worker.py'),TEST=False,seconds=time.time()-start)
   save(folder/'DONE.json',result);rows[kind+str(dim)]=result;print('DONE',domain,layer,kind,result['accepted_updates'],result['stop_reason'],flush=True)
   del x,xv,y,model,opt;torch.cuda.empty_cache()
  save(leaf/'DONE.json',dict(domain=domain,layer=layer,results=rows,seconds=time.time()-begin,host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,TEST=False))
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
