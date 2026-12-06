"""Fixed raw causal Prefix probes, Simple position batches, three weight decays."""
import os,sys,json,time,hashlib,importlib.util,fcntl,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np,torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
DEVICE=torch.device('cpu')
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/correction_prefix_wd_simple_adam_seed43_20261206')
PARENT=Path('/workspace/streaming_hd/ours/correction_readout_raw_probe_seed43_20261206')
spec=importlib.util.spec_from_file_location('raw_reference',PARENT/'worker.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw);raw.HERE=S;raw.m.HERE=S
from trainval_reader import load
raw.m.old_data=load
rd=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def cpu(v):
 if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
 if isinstance(v,dict):return{k:cpu(x)for k,x in v.items()}
 if isinstance(v,list):return[cpu(x)for x in v]
 if isinstance(v,tuple):return tuple(cpu(x)for x in v)
 return v
def checkpoint(p,model,opt,epoch,updates,rng):
 q=p.with_name(p.name+'.pending');torch.save(dict(model=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),epoch=epoch,optimizer_updates=updates,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],order_rng=rng.get_state(),TRAIN_VAL_only=True),q);q.replace(p)
def gate():
 assert all(r['split']in ['train','val']for d in rd(S/'SPLIT.json')['domains'].values()for r in d['records'])
 for d,n in {'Logic':[3479,1151],'Factuality':[5098,1672],'Science':[62558,19048]}.items():assert[len(raw.events(d,p))for p in ['train','val']]==n
 x=np.arange(37*5120,dtype=np.float32).reshape(37,5120)/1000;spans=[(0,7),(9,13),(15,24),(29,37)];got=raw.pools(x,spans,0,('prefix_exp',))['prefix_exp']
 for i,(start,end)in enumerate(spans):
  w=np.exp(.003*(np.arange(1,end+1,dtype=np.float64)-end));expected=np.einsum('ij,i->j',x[:end],w,dtype=np.float64)/w.sum();np.testing.assert_allclose(got[i],expected.astype(np.float32),rtol=2e-6,atol=2e-6)
 changed=x.copy();changed[13:]+=10000;np.testing.assert_array_equal(raw.pools(changed,spans[:2],0,('prefix_exp',))['prefix_exp'],got[:2])
 mod=sys.modules['model'];torch.manual_seed(42);reference=mod.OrderedHeads(5120,'linear');torch.manual_seed(42);model=torch.nn.Linear(5120,1);ps=list(reference.step.parameters());assert torch.equal(ps[0],model.weight)and torch.equal(ps[1],model.bias)
 save(R/'reports/INPUT_MODEL_GATE.json',dict(status='PASS',causal_prefix_exp_matches_reference=True,future_tokens_cannot_change_earlier_prefix=True,Simple_linear_initialization_exact=True,TRAIN_VAL_only=True,TEST=False,reference_model_SHA256=sha(mod.__file__),pooling_SHA256=sha(Path(sys.modules['pooling'].__file__)),torch_version=torch.__version__))
def inputs(domain,layer,leaf):
 arrays,proof=raw.inputs(domain,['train','val'],layer);assert set(arrays)=={'train','val'};out={};pins={};features=leaf/'features';features.mkdir(exist_ok=True)
 order_reference=Path('/workspace/qwen_relation/results/correction_step_learnable_adam_seed43_20261206')/domain/'packed/INDEX.json';previous=rd(order_reference);assert previous['split_SHA256']==sha(S/'SPLIT.json') and previous['TEST']is False
 for part,v in arrays.items():
  lookup={k:i for i,k in enumerate(v['keys'])};keys=np.asarray(previous['parts'][part]['keys']);order=np.asarray([lookup[k]for k in keys]);labels=v['y'][order];assert labels.tolist()==previous['parts'][part]['y']
  x=v['c'][order];assert x.dtype==np.float32 and x.shape==(len(labels),5120)and np.isfinite(x).all()
  p=features/(part+'_c.npy');np.save(p,x);np.savez_compressed(features/(part+'_positions.npz'),position_id=keys,y=labels);pins[part]=dict(bytes=p.stat().st_size,SHA256=sha(p),shape=list(x.shape))
  out[part]=dict(x=torch.from_numpy(x).to(DEVICE),y=torch.tensor(labels,dtype=torch.float32,device=DEVICE),labels=labels,keys=keys)
 assert not {k.rsplit(':',1)[0]for k in out['train']['keys']}&{k.rsplit(':',1)[0]for k in out['val']['keys']}
 save(leaf/'INPUT_PINS.json',dict(domain=domain,layer=layer,split_SHA256=sha(S/'SPLIT.json'),source_pins=proof,pooled_files=pins,batch_order_reference_SHA256=sha(order_reference),same_position_order_as_previous_e_trial=True,originals_retained=True,TEST=False));return out
def evaluate(model,d):
 with torch.no_grad():logit=model(d['x']).flatten().cpu().numpy();score=torch.from_numpy(logit).sigmoid().numpy()
 y=d['labels'];assert np.isfinite(logit).all()
 return dict(BCE=float(np.mean(np.logaddexp(0,logit.astype(np.float64))-y*logit)),AUROC=float(roc_auc_score(y,score)),AP=float(average_precision_score(y,score))),dict(position_id=d['keys'],y=y,score=score,logit=logit)
def fit(domain):
 cfg=rd(S/'config.json');layer=cfg['domains'][domain];leaf=R/domain;leaf.mkdir(exist_ok=True)
 with(leaf/'.owner').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);save(leaf/'PHASE.json',dict(phase='LOADING_FIXED_PREFIX',time=time.time()));data=inputs(domain,layer,leaf);gc.collect();save(leaf/'PHASE.json',dict(phase='FITTING',allocated=0,time=time.time()))
  for arm,wd in cfg['arms'].items():
   folder=leaf/arm;folder.mkdir(exist_ok=True);assert not(folder/'DONE.json').exists();torch.manual_seed(42);model=torch.nn.Linear(5120,1).to(DEVICE);opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=wd);rng=torch.Generator().manual_seed(42);points=[];batch_points=[];updates=0;best=None;best_row=None;start=time.time()
   for epoch in range(101):
    if epoch:
     order=torch.randperm(len(data['train']['labels']),generator=rng);assert torch.equal(order.sort().values,torch.arange(len(order)))
     for batch_no,ix in enumerate(order.split(256)):
      j=ix.to(DEVICE);opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(model(data['train']['x'][j]).flatten(),data['train']['y'][j]);assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all()for p in model.parameters());opt.step();updates+=1;batch_points.append(dict(update=updates,epoch=epoch,batch=batch_no,positions=len(ix),TRAIN_batch_BCE_before_update=float(loss.detach())))
      if time.time()>rd(R/'BUDGET.json')['deadline']-100 or(R/'STOP').exists():
       checkpoint(folder/'resume.pt',model,opt,epoch,updates,rng);save(folder/'RESUME_ORDER.json',dict(epoch=epoch,order=order.tolist(),next_batch=batch_no+1));save(folder/'CURVE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),points=points,TEST=False));save(folder/'BATCH_CURVE.json',dict(points=batch_points,TEST=False));save(folder/'PARTIAL.json',dict(epoch=epoch,updates=updates,TEST=False));return
    train,pt=evaluate(model,data['train']);val,pv=evaluate(model,data['val']);reg=.5*wd*sum(float(p.detach().square().sum())for p in model.parameters());row=dict(iteration=epoch,epoch=epoch,optimizer_updates=updates,TRAIN_BCE=train['BCE'],TRAIN_objective=train['BCE']+reg,TRAIN_AUROC=train['AUROC'],VAL_AUROC=val['AUROC'],VAL_AP=val['AP'],elapsed_seconds=time.time()-start);points.append(row)
    if epoch and(best is None or(val['AUROC'],val['AP'])>best):
     best=(val['AUROC'],val['AP']);best_row=row;checkpoint(folder/'best.pt',model,opt,epoch,updates,rng)
     for part,pred in [('train',pt),('val',pv)]:np.savez_compressed(folder/('best_'+part+'.npz'),**pred)
    save(folder/'CURVE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),points=points,TEST=False));save(folder/'BATCH_CURVE.json',dict(points=batch_points,TEST=False));save(leaf/'PROGRESS.json',dict(arm=arm,weight_decay=wd,epoch=epoch,best_epoch=None if best_row is None else best_row['epoch'],updates=updates,elapsed=time.time()-start,time=time.time()));print('EPOCH',domain,arm,epoch,train['AUROC'],val['AUROC'],flush=True)
    if epoch:checkpoint(folder/'resume.pt',model,opt,epoch,updates,rng)
    if epoch and epoch-best_row['epoch']>=10:break
   checkpoint(folder/'final.pt',model,opt,epoch,updates,rng)
   for part,pred in [('train',pt),('val',pv)]:np.savez_compressed(folder/(part+'.npz'),**pred)
   save(folder/'DONE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),weight_decay=wd,epochs=epoch,optimizer_updates=updates,stop_reason='VAL_patience10'if epoch-best_row['epoch']>=10 else'max100epochs',last=row,best_VAL=best_row,curve_SHA256=sha(folder/'CURVE.json'),batch_curve_SHA256=sha(folder/'BATCH_CURVE.json'),checkpoint_SHA256=sha(folder/'final.pt'),source_SHA256=sha(S/'worker.py'),TEST=False));del model,opt;gc.collect();torch.cuda.empty_cache() if torch.cuda.is_available() else None
  save(leaf/'DONE.json',dict(domain=domain,layer=layer,arms=list(cfg['arms']),TEST=False))
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='fit':fit(sys.argv[2])
