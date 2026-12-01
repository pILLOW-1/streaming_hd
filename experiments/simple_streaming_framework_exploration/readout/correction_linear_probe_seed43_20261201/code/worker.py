"""Matched e/c logistic probes for correction versus continuation; TRAIN fit/VAL select."""
import os,sys,json,time,hashlib,importlib.util,fcntl
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,average_precision_score
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'a2_original'))
spec=importlib.util.spec_from_file_location('native_probe_inputs',BASE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from pooling import pools
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;m.HERE=HERE;m.ROOT=ROOT
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def eligible(rows):
 result=[]
 for row in rows:
  prev=dict(zip(row['retained_original_step_ids'],row['prefix_hallucination']))
  for step,y,c in zip(row['retained_original_step_ids'],row['step_hallucination'],row['prefix_hallucination']):
   if step>0 and prev.get(step-1,0)==1 and y==0:result.append((row['sample_id'],step,1-c))
 return result
def inputs(domain,parts,layer):
 plan=m.rd(HERE/'SPLIT.json');events={part:eligible([r for r in plan['domains'][domain]['records']if r['split']==part])for part in parts};wanted={}
 for values in events.values():
  for sample,step,y in values:wanted.setdefault(sample,set()).add(step)
 blocks={};proof=[]
 for oldpart in ['train','val','test']:
  old=m.old_data(domain,oldpart);path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy'];assert path.stat().st_size==pin['bytes']and pin['layer']==layer
  raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2')and raw.shape==(old.receipt['tokens'],5120)
  for offset,origin,spans,history,slots,retained in old.history:
   sample=str(old.keys[slots.start]).rsplit(':',1)[0]
   if sample not in wanted:continue
   selected=sorted(wanted[sample]);last=max(selected);end=spans[last][1]-origin;visible=(raw[offset:offset+end].astype(np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all()
   e=pools(visible,[spans[i]for i in selected],origin,('step_exp',))['step_exp']
   prior=[i for i in retained if i<=last];c=pools(visible,[spans[i]for i in prior],origin,('prefix_exp',))['prefix_exp'];lookup={step:j for j,step in enumerate(prior)}
   for j,step in enumerate(selected):blocks[(sample,step)]=(e[j].copy(),c[lookup[step]].copy())
  proof.append(dict(old_split=oldpart,path=str(path),bytes=pin['bytes'],pins=old.pins));raw._mmap.close()
 assert set(blocks)=={(s,i)for values in events.values()for s,i,y in values}
 result={}
 for part,values in events.items():
  result[part]=dict(keys=np.asarray([s+':'+str(i)for s,i,y in values]),y=np.asarray([y for s,i,y in values]),e=np.stack([blocks[(s,i)][0]for s,i,y in values]),c=np.stack([blocks[(s,i)][1]for s,i,y in values]))
 return result,proof
def metrics(y,p):return dict(AUROC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)))
def fit(domain,layer):
 m.setup();leaf=ROOT/domain/f'layer_{layer:02d}';leaf.mkdir(parents=True,exist_ok=True)
 with(leaf/'.fit.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if(leaf/'DONE.json').exists():return
  data,proof=inputs(domain,['train','val'],layer);rows={}
  for kind in ['e','c']:
   torch.manual_seed(42);x=torch.from_numpy(data['train'][kind]).cuda();mean=x.mean(0);scale=x.std(0,unbiased=False);scale=torch.where(scale>0,scale,torch.ones_like(scale));x=(x-mean)/scale
   y=torch.as_tensor(data['train']['y'],device='cuda',dtype=torch.float32);model=torch.nn.Linear(5120,1).cuda()
   with torch.no_grad():model.weight.zero_();model.bias.zero_()
   opt=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=100,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-9)
   def closure():
    opt.zero_grad();loss=F.binary_cross_entropy_with_logits(model(x).flatten(),y)+.5*model.weight.square().sum()/len(y);loss.backward();return loss
   opt.step(closure);final_loss=float(closure().detach());gradient=max(float(p.grad.abs().max())for p in model.parameters());pred={}
   with torch.inference_mode():
    pred['train']=model(x).flatten().sigmoid().cpu().numpy();pred['val']=model((torch.from_numpy(data['val'][kind]).cuda()-mean)/scale).flatten().sigmoid().cpu().numpy()
   for part in ['train','val']:np.savez_compressed(leaf/(kind+'.'+part+'.npz'),position_id=data[part]['keys'],y=data[part]['y'],score=pred[part])
   m.atomic_torch(leaf/(kind+'.pt'),dict(weight=model.weight.detach().cpu(),bias=model.bias.detach().cpu(),mean=mean.cpu(),scale=scale.cpu()))
   rows[kind]=dict(layer=layer,input=kind,train=metrics(data['train']['y'],pred['train']),val=metrics(data['val']['y'],pred['val']),iterations=opt.state[model.weight].get('n_iter'),gradient_max_abs=gradient,final_objective=final_loss,checkpoint_SHA256=m.sha(leaf/(kind+'.pt')))
   del x,model,opt;torch.cuda.empty_cache()
  save(leaf/'INPUT_PINS.json',dict(split_SHA256=m.sha(HERE/'SPLIT.json'),sources=proof,pooling_SHA256=m.sha(BASE/'a2_original/pooling.py')))
  save(leaf/'DONE.json',dict(domain=domain,layer=layer,results=rows,worker_SHA256=m.sha(__file__)))
  print('DONE',domain,layer,rows,flush=True)
def finalize(domain):
 m.setup();rows=[m.rd(ROOT/domain/f'layer_{l:02d}'/'DONE.json')for l in range(1,65)];summary={}
 for kind in ['e','c']:
  winner=max((r['results'][kind]for r in rows),key=lambda r:(r['val']['AUROC'],r['val']['AP'],-r['layer']));out=ROOT/domain/kind;out.mkdir(exist_ok=True)
  if(out/'TEST_COMPLETE.json').exists():summary[kind]=m.rd(out/'TEST_COMPLETE.json');continue
  save(out/'FROZEN.json',winner);data,proof=inputs(domain,['test'],winner['layer']);d=data['test'];state=torch.load(ROOT/domain/f"layer_{winner['layer']:02d}"/(kind+'.pt'),weights_only=True,map_location='cuda');assert not(out/'TEST_STARTED.json').exists()
  save(out/'TEST_STARTED.json',dict(selection=winner,split_SHA256=m.sha(HERE/'SPLIT.json')))
  with torch.inference_mode():p=F.linear((torch.from_numpy(d[kind]).cuda()-state['mean'])/state['scale'],state['weight'],state['bias']).flatten().sigmoid().cpu().numpy()
  np.savez_compressed(out/'test.npz',position_id=d['keys'],y=d['y'],score=p);summary[kind]=dict(selection=winner,test=metrics(d['y'],p),positions=len(p),correction=int(d['y'].sum()),continuation=int(len(p)-d['y'].sum()),prediction_SHA256=m.sha(out/'test.npz'));save(out/'TEST_COMPLETE.json',summary[kind])
 save(ROOT/domain/'COMPLETE.json',summary);print('DOMAIN_COMPLETE',domain,summary,flush=True)
def gate():
 m.setup();np.random.seed(42);x=np.random.randn(60,5120).astype(np.float32);spans=[(i*3,(i+1)*3)for i in range(20)];selected=[2,7,15];allp=pools(x,spans,0,('step_exp','prefix_exp'));sube=pools(x,[spans[i]for i in selected],0,('step_exp',))['step_exp'];prefix=pools(x[:48],spans[:16],0,('prefix_exp',))['prefix_exp'];assert np.array_equal(sube,allp['step_exp'][selected])and np.array_equal(prefix[selected],allp['prefix_exp'][selected]);save(ROOT/'reports/INPUT_GATE.json',dict(status='PASS',selected_step_pool_bitwise=True,prefix_endpoint_rounding_bitwise=True,worker_SHA256=m.sha(__file__),pooling_SHA256=m.sha(BASE/'a2_original/pooling.py')))
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='finalize':finalize(sys.argv[2])
