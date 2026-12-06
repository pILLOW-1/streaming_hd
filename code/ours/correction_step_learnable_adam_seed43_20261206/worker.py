"""Full-batch Adam, TRAIN/VAL only, shared packed frozen tokens per domain."""
import os,sys,json,time,hashlib,fcntl,subprocess,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np,torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
from probe_model import Probe,gate as model_gate
from input import pack,raw
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_step_learnable_adam_seed43_20261206')
rd=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def cpu(v):
 if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
 if isinstance(v,dict):return {k:cpu(x)for k,x in v.items()}
 if isinstance(v,list):return [cpu(x)for x in v]
 if isinstance(v,tuple):return tuple(cpu(x)for x in v)
 return v
def checkpoint(p,model,opt,iteration):
 q=p.with_name(p.name+'.pending');torch.save(dict(model=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),iteration=iteration,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),TRAIN_VAL_only=True),q);q.replace(p)
def gate():
 assert all(r['split']in ['train','val']for d in rd(HERE/'SPLIT.json')['domains'].values()for r in d['records'])
 for d,counts in {'Logic':[3479,1151],'Factuality':[5098,1672],'Science':[62558,19048]}.items():assert [len(raw.events(d,s))for s in ['train','val']]==counts
 save(ROOT/'reports/INPUT_MODEL_GATE.json',model_gate()|dict(TRAIN_VAL_only=True,TEST=False,torch_version=torch.__version__))
def batches(offsets,cap=8192):
 first=0
 for i in range(1,len(offsets)):
  if offsets[i]-offsets[first]>cap and i-1>first:yield(first,i-1,offsets[first],offsets[i-1]);first=i-1
 if first<len(offsets)-1:yield(first,len(offsets)-1,offsets[first],offsets[-1])
def resident(part,path):
 digest=hashlib.sha256()
 with path.open('rb')as f:
  while b:=f.read(64*2**20):digest.update(b)
 assert digest.hexdigest()==part['SHA256'] and path.stat().st_size==part['bytes']
 mmap=np.memmap(path,dtype='<u2',mode='c',shape=(part['tokens'],5120));h=torch.from_numpy(mmap).view(torch.bfloat16);h=h.cuda() if path.name.startswith('train') else h;del mmap
 offsets=part['offsets'];lengths=np.diff(offsets);assert np.all(lengths>0)
 pos=torch.from_numpy(np.concatenate([3*np.linspace(0,1,int(n),dtype=np.float32)for n in lengths])).cuda();lengths=torch.from_numpy(lengths).cuda()
 out=dict(h=h,lengths=lengths,pos=pos,batches=list(batches(offsets)),y=torch.tensor(part['y'],dtype=torch.float32,device='cuda'),keys=np.asarray(part['keys']),labels=np.asarray(part['y']))
 x=torch.empty((len(part['y']),5120),device='cuda')
 with torch.no_grad():
  for a,b,l,r in out['batches']:
   lens=lengths[a:b];v=h[l:r].to(device='cuda',dtype=torch.float32);weight=pos[l:r].exp();weight=weight/torch.repeat_interleave(torch.segment_reduce(weight,'sum',lengths=lens),lens);x[a:b]=torch.segment_reduce(v*weight[:,None],'sum',lengths=lens)
 out['x']=x;return out
def evaluate(model,data,fixed):
 with torch.no_grad():
  if fixed:logits=model.pooled_logits(data['x'])
  else:
   logits=torch.empty(len(data['labels']),device='cuda')
   for a,b,l,r in data['batches']:logits[a:b]=model.token_logits(data['h'][l:r].to(device='cuda',dtype=torch.float32),data['lengths'][a:b],data['pos'][l:r])
  logits=logits.cpu().numpy();score=torch.from_numpy(logits).sigmoid().numpy()
 y=data['labels'];assert np.isfinite(logits).all()
 return dict(BCE=float(np.mean(np.logaddexp(0,logits.astype(np.float64))-y*logits)),AUROC=float(roc_auc_score(y,score)),AP=float(average_precision_score(y,score))),dict(position_id=data['keys'],y=y,score=score,logit=logits)
def reserve(domain,need):
 ctl=ROOT/'control';total=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip())*2**20
 assert need<total-2*2**30,('Insufficient GPU memory',domain,need,total)
 while time.time()<rd(ROOT/'BUDGET.json')['deadline']-150:
  with(ctl/'gpu.lock').open('a')as f:
   fcntl.flock(f,fcntl.LOCK_EX);p=ctl/'GPU_OWNERS.json';owners=rd(p)if p.exists()else {};owners={k:v for k,v in owners.items()if Path('/proc/'+str(v['pid'])).exists()}
   if sum(v['bytes']for v in owners.values())+need<total-2*2**30:
    assert domain not in owners;owners[domain]=dict(pid=os.getpid(),bytes=need,time=time.time());save(p,owners);return
  time.sleep(2)
 raise RuntimeError('Deadline before memory admission')
def release(domain):
 ctl=ROOT/'control'
 with(ctl/'gpu.lock').open('a')as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=ctl/'GPU_OWNERS.json';j=rd(p);assert j[domain]['pid']==os.getpid();del j[domain];save(p,j)
def fit(domain):
 cfg=rd(HERE/'config.json');layer=cfg['domains'][domain];leaf=ROOT/domain;leaf.mkdir(exist_ok=True)
 with(leaf/'.owner').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  save(leaf/'PHASE.json',dict(phase='PACKING',time=time.time()));meta=pack(domain,layer,leaf/'packed');need=meta['parts']['train']['bytes']+sum(len(p['y'])*5120*4 for p in meta['parts'].values())+1280*2**20
  save(leaf/'PHASE.json',dict(phase='WAITING_GPU_MEMORY',need_bytes=need,time=time.time()));reserve(domain,need)
  try:
   data={p:resident(v,leaf/'packed'/(p+'.bf16.bin'))for p,v in meta['parts'].items()};assert not {k.rsplit(':',1)[0]for k in data['train']['keys']}&{k.rsplit(':',1)[0]for k in data['val']['keys']}
   save(leaf/'PHASE.json',dict(phase='FITTING',need_bytes=need,allocated=torch.cuda.memory_allocated(),time=time.time()))
   for arm in cfg['arms']:
    folder=leaf/arm;folder.mkdir(exist_ok=True);assert not(folder/'DONE.json').exists(),'Never duplicate an accepted fit';fixed=arm=='FixedExpAdam';torch.manual_seed(42);model=Probe(learnable=not fixed).cuda()
    init=torch.nn.Linear(5120,1)
    with torch.no_grad():model.w.copy_(init.weight[0]);model.b.copy_(init.bias[0])
    opt=torch.optim.Adam([p for p in model.parameters()if p.requires_grad],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.0001);points=[];batch_points=[];best=None;start=time.time();best_row=None;rng=torch.Generator().manual_seed(42);updates=0
    for epoch in range(101):
     if epoch:
      order=torch.randperm(len(data['train']['labels']),generator=rng)
      assert torch.equal(order.sort().values,torch.arange(len(order)))
      for batch_no,ix in enumerate(order.split(256)):
       opt.zero_grad(set_to_none=True);n=len(ix);loss_sum=0.
       if fixed:
        d=data['train'];j=ix.cuda();loss=F.binary_cross_entropy_with_logits(model.pooled_logits(d['x'][j]),d['y'][j]);loss.backward();loss_sum=float(loss.detach())*n
       else:
        d=data['train'];offsets=meta['parts']['train']['offsets'];micro=[];tokens=0;groups=[]
        for item in ix.tolist():
         size=offsets[item+1]-offsets[item]
         if micro and tokens+size>8192:groups.append(micro);micro=[];tokens=0
         micro.append(item);tokens+=size
        if micro:groups.append(micro)
        for ids in groups:
         token_ids=torch.cat([torch.arange(offsets[i],offsets[i+1])for i in ids]).cuda();j=torch.tensor(ids,device='cuda');h=d['h'].index_select(0,token_ids).float()
         loss=F.binary_cross_entropy_with_logits(model.token_logits(h,d['lengths'][j],d['pos'][token_ids]),d['y'][j],reduction='sum')/n;loss.backward();loss_sum+=float(loss.detach())*n
       assert all(p.grad is None or torch.isfinite(p.grad).all()for p in model.parameters());opt.step();updates+=1;batch_points.append(dict(update=updates,epoch=epoch,batch=batch_no,positions=n,TRAIN_batch_BCE_before_update=loss_sum/n))
       if time.time()>rd(ROOT/'BUDGET.json')['deadline']-100 or(ROOT/'STOP').exists():
        checkpoint(folder/'resume.pt',model,opt,epoch);save(folder/'RESUME_ORDER.json',dict(epoch=epoch,next_batch=batch_no+1,updates=updates,order=order.tolist(),order_rng=rng.get_state().tolist()));save(folder/'CURVE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),points=points,TEST=False));save(folder/'BATCH_CURVE.json',dict(points=batch_points,TEST=False));save(folder/'PARTIAL.json',dict(epoch=epoch,updates=updates,TEST=False));return
     train,pt=evaluate(model,data['train'],fixed);val,pv=evaluate(model,data['val'],fixed)
     reg=.00005*sum(float(p.detach().square().sum())for p in model.parameters()if p.requires_grad)
     row=dict(iteration=epoch,epoch=epoch,optimizer_updates=updates,TRAIN_BCE=train['BCE'],TRAIN_objective=train['BCE']+reg,TRAIN_AUROC=train['AUROC'],VAL_AUROC=val['AUROC'],VAL_AP=val['AP'],elapsed_seconds=time.time()-start);points.append(row)
     if epoch and(best is None or(val['AUROC'],val['AP'])>best):
      best=(val['AUROC'],val['AP']);best_row=row;checkpoint(folder/'best.pt',model,opt,epoch)
      for part,pred in [('train',pt),('val',pv)]:np.savez_compressed(folder/('best_'+part+'.npz'),**pred)
     save(folder/'CURVE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),points=points,TEST=False));save(folder/'BATCH_CURVE.json',dict(points=batch_points,TEST=False));save(leaf/'PROGRESS.json',dict(arm=arm,epoch=epoch,best_epoch=None if best_row is None else best_row['epoch'],updates=updates,elapsed=time.time()-start,time=time.time()));print('EPOCH',domain,arm,epoch,round(time.time()-start,2),train['AUROC'],val['AUROC'],flush=True)
     if epoch:
      checkpoint(folder/'resume.pt',model,opt,epoch);save(folder/'RESUME_ORDER.json',dict(completed_epoch=epoch,updates=updates,order_rng=rng.get_state().tolist()))
     if epoch and epoch-best_row['epoch']>=10:break
    checkpoint(folder/'final.pt',model,opt,epoch)
    for part,pred in [('train',pt),('val',pv)]:np.savez_compressed(folder/(part+'.npz'),**pred)
    save(folder/'DONE.json',dict(task=dict(domain=domain,layer=layer,arm=arm),epochs=epoch,optimizer_updates=updates,stop_reason='VAL_patience10'if epoch-best_row['epoch']>=10 else'max100epochs',last=row,best_VAL=best_row,curve_SHA256=sha(folder/'CURVE.json'),batch_curve_SHA256=sha(folder/'BATCH_CURVE.json'),checkpoint_SHA256=sha(folder/'final.pt'),source_SHA256=sha(HERE/'worker.py'),TEST=False,packed_SOURCE_SHA256={p:meta['parts'][p]['SHA256']for p in meta['parts']}));del model,opt;gc.collect();torch.cuda.empty_cache()
   save(leaf/'DONE.json',dict(domain=domain,layer=layer,arms=cfg['arms'],TEST=False))
  finally:release(domain)
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='fit':fit(sys.argv[2])
