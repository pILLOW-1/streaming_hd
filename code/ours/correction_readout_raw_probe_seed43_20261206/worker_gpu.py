"""Raw endpoint/e/c correction probes; shared causal feature reads, independent fits."""
import os,sys,json,time,hashlib,fcntl,importlib.util,resource
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/correction_readout_raw_probe_seed43_20261206')
REF=Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206')
spec=importlib.util.spec_from_file_location('fixed_inputs',REF/'worker.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
m=base.m;m.HERE=HERE
from pooling import pools
KINDS=['last','e','c']
def rd(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def stop():return time.time()>rd(ROOT/'BUDGET.json')['deadline']-55 or (ROOT/'STOP').exists()
def events(domain,part):
 out=[]
 for r in rd(HERE/'SPLIT.json')['domains'][domain]['records']:
  if r['split']!=part:continue
  prev=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']))
  for i,y,c in zip(r['retained_original_step_ids'],r['step_hallucination'],r['prefix_hallucination']):
   if i>0 and prev.get(i-1,0)==1 and y==0:out.append((r['sample_id'],i,1-c))
 return out
def inputs(domain,parts,layer):
 ev={p:events(domain,p) for p in parts};wanted={}
 for rows in ev.values():
  for sample,i,y in rows:wanted.setdefault(sample,set()).add(i)
 blocks={};proof=[]
 def pool_one(sample,visible,spans,origin):
  ids=sorted(wanted[sample]);selected=[spans[i] for i in ids]
  p=pools(visible,selected,origin,('last_token','step_exp','prefix_exp'))
  for j,i in enumerate(ids):blocks[(sample,i)]=(p['last_token'][j],p['step_exp'][j],p['prefix_exp'][j])
 if domain!='Science':
  for part in ['train','val','test']:
   old=m.old_data(domain,part);path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy']
   assert path.stat().st_size==pin['bytes'] and pin['layer']==layer
   raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2') and raw.shape==(old.receipt['tokens'],5120)
   for offset,origin,spans,history,slots,retained in old.history:
    sample=str(old.keys[slots.start]).rsplit(':',1)[0]
    if sample not in wanted:continue
    end=spans[max(wanted[sample])][1]-origin
    visible=(raw[offset:offset+end].astype(np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all()
    pool_one(sample,visible,spans,origin)
   proof.append(dict(old_split=part,bytes=pin['bytes'],pins=old.pins));raw._mmap.close()
 else:
  sourcecfg=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');mf=rd(sourcecfg/'SCIENCE_MANIFEST.json');close=rd(sourcecfg/'COPY_CLOSEOUT.json')
  assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
  pins={r['sample_id']:r for r in mf['files']};source=Path(close['destination']);verified=Path('/workspace/.science_copy_control_20261203/verified')
  for row in rd(HERE/'SPLIT.json')['domains'][domain]['records']:
   sample=row['sample_id']
   if sample not in wanted:continue
   pin=pins[sample];p=source/pin['relative_path'];before=p.stat();v=rd(verified/(sample+'.json'))
   assert v['status']=='verified' and v['SHA256']==pin['SHA256'] and [before.st_size,before.st_mtime_ns,before.st_ino]==v['signature'][:3]
   assert row['native_input_SHA256']==pin['native_input_SHA256']
   raw=np.load(p,mmap_mode='r',allow_pickle=False);assert list(raw.shape)==pin['shape'] and raw.dtype==np.dtype('<u2')
   end=row['all_spans'][max(wanted[sample])][1]-row['origin'];visible=(np.array(raw[layer-1,:end],dtype=np.uint32)<<16).view(np.float32)
   assert np.isfinite(visible).all();pool_one(sample,visible,row['all_spans'],row['origin']);raw._mmap.close()
   after=p.stat();assert (before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
  proof=[dict(manifest_sha256=sha(sourcecfg/'SCIENCE_MANIFEST.json'),acceptance_sha256=sha(sourcecfg/'COPY_ACCEPTANCE.json'),originals_retained=True)]
 assert set(blocks)=={(s,i) for rows in ev.values() for s,i,y in rows}
 result={}
 for part,rows in ev.items():
  result[part]=dict(keys=np.asarray([s+':'+str(i) for s,i,y in rows]),y=np.asarray([y for s,i,y in rows]))
  for k,kind in enumerate(KINDS):result[part][kind]=np.stack([blocks[(s,i)][k] for s,i,y in rows])
  assert set(result[part]['y'])=={0,1}
 return result,proof
def metrics(y,p):return dict(AUROC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)))
def fit(domain,layer):
 leaf=ROOT/domain/f'layer_{layer:02d}';leaf.mkdir(parents=True,exist_ok=True)
 with (leaf/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (leaf/'DONE.json').exists() or stop():return
  start=time.time();data,proof=inputs(domain,['train','val'],layer)
  assert not {k.rsplit(':',1)[0] for k in data['train']['keys']}&{k.rsplit(':',1)[0] for k in data['val']['keys']}
  rows={}
  for kind in KINDS:
   done=leaf/(kind+'.DONE.json')
   if done.exists():rows[kind]=rd(done);continue
   if stop():return
   x=torch.from_numpy(data['train'][kind]).cuda();assert x.dtype==torch.float32 and torch.isfinite(x).all()
   y=torch.from_numpy(data['train']['y']).float().cuda();model=torch.nn.Linear(5120,1).cuda()
   with torch.no_grad():model.weight.zero_();model.bias.zero_()
   opt=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=100,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-9)
   def closure():
    opt.zero_grad();loss=F.binary_cross_entropy_with_logits(model(x).flatten(),y)+.5*model.weight.square().sum()/len(y);assert torch.isfinite(loss);loss.backward();return loss
   opt.step(closure);loss=float(closure().detach());gradient=max(float(p.grad.abs().max()) for p in model.parameters())
   vals={}
   with torch.inference_mode():
    for part in ['train','val']:
     score=model(torch.from_numpy(data[part][kind]).cuda()).flatten().sigmoid().cpu().numpy();assert np.isfinite(score).all()
     np.savez_compressed(leaf/(kind+'.'+part+'.npz'),position_id=data[part]['keys'],y=data[part]['y'],score=score);vals[part]=metrics(data[part]['y'],score)
   q=leaf/(kind+'.pending');torch.save(dict(weight=model.weight.detach().cpu(),bias=model.bias.detach().cpu()),q);q.replace(leaf/(kind+'.pt'))
   rows[kind]=dict(layer=layer,input=kind,**vals,iterations=opt.state[model.weight]['n_iter'],gradient_max_abs=gradient,objective=loss,normalization='NONE',checkpoint_SHA256=sha(leaf/(kind+'.pt')));save(done,rows[kind])
  save(leaf/'INPUT_PINS.json',dict(split_SHA256=sha(HERE/'SPLIT.json'),sources=proof,normalization='NONE'))
  save(leaf/'DONE.json',dict(domain=domain,layer=layer,results=rows,worker_SHA256=sha(__file__),seconds=time.time()-start,host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
  print('DONE',domain,layer,round(time.time()-start,2),flush=True)
def finalize(domain):
 out=ROOT/domain
 with (out/'.test.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  rows=[rd(out/f'layer_{l:02d}/DONE.json') for l in range(1,65)];winners={k:max((r['results'][k] for r in rows),key=lambda r:(r['val']['AUROC'],r['val']['AP'],-r['layer'])) for k in KINDS}
  result={}
  for layer in sorted({r['layer'] for k,r in winners.items() if not (out/k/'TEST_COMPLETE.json').exists()}):
   data,_=inputs(domain,['test'],layer);d=data['test']
   for kind,win in winners.items():
    if win['layer']!=layer or (out/kind/'TEST_COMPLETE.json').exists():continue
    folder=out/kind;folder.mkdir(exist_ok=True);assert not (folder/'TEST_STARTED.json').exists(),'Never repeat TEST'
    save(folder/'FROZEN.json',win);state=torch.load(out/f'layer_{layer:02d}'/(kind+'.pt'),weights_only=True)
    save(folder/'TEST_STARTED.json',dict(time=time.time(),selection=win))
    with torch.inference_mode():p=F.linear(torch.from_numpy(d[kind]).cuda(),state['weight'].cuda(),state['bias'].cuda()).flatten().sigmoid().cpu().numpy()
    np.savez_compressed(folder/'test.npz',position_id=d['keys'],y=d['y'],score=p)
    save(folder/'TEST_COMPLETE.json',dict(selection=win,test=metrics(d['y'],p),positions=len(p),correction=int(d['y'].sum()),continuation=int((1-d['y']).sum()),prediction_SHA256=sha(folder/'test.npz'),time=time.time()))
  for kind in KINDS:result[kind]=rd(out/kind/'TEST_COMPLETE.json')
  save(out/'COMPLETE.json',result)
def gate():
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.manual_seed(42);xx=torch.randn(127,5120);yy=torch.randint(0,2,(127,)).float();ww=torch.randn(1,5120)*.001;bb=torch.tensor([.02]);ref=[]
 for dev in ['cpu','cuda']:
  w=ww.to(dev).clone().requires_grad_();b=bb.to(dev).clone().requires_grad_();logit=F.linear(xx.to(dev),w,b).flatten();loss=F.binary_cross_entropy_with_logits(logit,yy.to(dev))+.5*w.square().sum()/len(yy);loss.backward();ref.append((logit.detach().cpu(),loss.detach().cpu(),w.grad.cpu(),b.grad.cpu()))
 for a,b in zip(ref[0],ref[1]):torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
 x=np.arange(20*5120,dtype=np.float32).reshape(20,5120)/1000;spans=[(i*4,(i+1)*4) for i in range(5)]
 a=pools(x,spans,0,('last_token','step_exp','prefix_exp'));b=pools(x,[spans[i] for i in [1,4]],0,('last_token','step_exp','prefix_exp'))
 assert np.array_equal(a['last_token'],x[np.array([b for a,b in spans])-1])
 for kind in a:np.testing.assert_allclose(b[kind],a[kind][[1,4]],rtol=2e-6,atol=2e-6)
 assert all(len(events(d,p))>0 for d in ['Logic','Factuality','Science'] for p in ['train','val','test'])
 save(ROOT/'reports/GPU_INPUT_GATE.json',dict(status='PASS',last_token_exact=True,selected_pool_reference=True,normalization='NONE',worker_SHA256=sha(__file__)))
if __name__=='__main__':
 if sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='finalize':finalize(sys.argv[2])
 elif sys.argv[1]=='gate':gate()
