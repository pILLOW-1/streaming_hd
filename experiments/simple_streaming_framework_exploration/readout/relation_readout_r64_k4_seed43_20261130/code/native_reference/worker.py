"""Fresh random-split detectors; source readouts and objectives are unchanged."""
import argparse,fcntl,hashlib,importlib.util,json,os,random,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCRATCH=Path('/tmp/qwen_random622_streaming_a2_20261120')
sys.path.insert(0,str(HERE/'a2_original'))
from history import HistorySplit
from memory_model import MemoryHeads
from model import objective
import train_memory as a2
from run import save_json
spec=importlib.util.spec_from_file_location('stream_original',HERE/'streaming_original/run.py')
stream=importlib.util.module_from_spec(spec);spec.loader.exec_module(stream)

def rd(p):return json.loads(Path(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_torch(p,obj):
 q=p.with_suffix('.pending');torch.save(obj,q);q.replace(p)
def setup():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.manual_seed(42);random.seed(42);np.random.seed(42)

class Dataset:
 def __init__(self,domain,part):
  self.domain=domain;self.part=part;plan=rd(HERE/'SPLIT.json')
  self.records=[r for r in plan['domains'][domain]['records'] if r['split']==part]
  self.keys=np.asarray([f"{r['sample_id']}:{i}" for r in self.records for i in r['retained_original_step_ids']])
  self.y=np.asarray([y for r in self.records for y in r['step_hallucination']]);self.c=np.asarray([c for r in self.records for c in r['prefix_hallucination']])
  self.group=np.asarray([r['sample_id'] for r in self.records for _ in r['retained_original_step_ids']])
  self.prior=np.asarray([any(r['prefix_hallucination'][:j]) for r in self.records for j in range(len(r['retained_original_step_ids']))])
  self.pins={'split_sha256':sha(HERE/'SPLIT.json'),'domain':domain,'split':part,'positions_sha256':hashlib.sha256(json.dumps(self.keys.tolist()).encode()).hexdigest()}
  assert len(set(self.keys))==len(self.keys) and set(self.y)==set(self.c)=={0,1}

def old_data(domain,part):
 index=Path('/workspace/qwen_relation/indexes/qwen_c18_frozen_history_20261114')/f'{domain}.{part}.json'
 idx=rd(index);lookup={r['sample_id']:r for r in idx['rows']}
 records=[r for r in rd(HERE/'SPLIT.json')['domains'][domain]['records'] if r['old_split']==part]
 rows=[]
 # Match the original physical trajectory order, retaining every original Step.
 records.sort(key=lambda r:next(j for j,x in enumerate(idx['rows']) if x['sample_id']==r['sample_id']))
 for r in records:
  native=lookup[r['sample_id']];ids=r['retained_original_step_ids']
  rows.append(dict(sample_id=r['sample_id'],origin=native['origin'],token_sha=native['token_sha'],retained_original_step_ids=ids,step_token_spans=[native['step_token_spans'][i] for i in ids],step_hallucination=r['step_hallucination'],prefix_hallucination=r['prefix_hallucination']))
 return HistorySplit(domain,part,{'full_sha':idx['full_sha']},index,labels=rows)

def layer_cache(domain,layer):
 root=SCRATCH/domain/f'layer_{layer:02d}';root.mkdir(parents=True,exist_ok=True)
 with (root/'.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  marker=root/'READY.json'
  if marker.exists():
   assert rd(marker)['split_sha256']==sha(HERE/'SPLIT.json')
   return root
  maps={}
  for part in ['train','val','test']:
   old=old_data(domain,part)
   shared=Path('/workspace/qwen_relation/shared_cache/readouts_v1');index=rd(shared/'INDEX.json') if (shared/'INDEX.json').exists() else {'entries':{}}
   cached={}
   for readout in ['step_exp_all_history','prefix_exp']:
    for entry in index['entries'].values():
     ident=entry['identity'];pins=ident.get('inputs',{})
     if (ident.get('domain'),ident.get('split'),ident.get('layer'),ident.get('readout'))!=(domain,part,layer,readout):continue
     if ident.get('pooling_source_sha256')!=sha(HERE/'a2_original/pooling.py'):continue
     # Pooling is label independent; bind physical tokens, history spans and
     # retained position order. Canonical labels were independently pinned.
     if any(pins.get(k)!=old.pins.get(k) for k in ['receipt','offsets','history_index','positions']):continue
     path=Path(entry['path'])
     if not path.exists():continue
     with (shared/(path.stem+'.lock')).open('a') as cache_lock:
      fcntl.flock(cache_lock,fcntl.LOCK_EX)
      if not path.exists():continue
      value=np.load(path,allow_pickle=False)
      assert hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()==entry['tensor_sha256']
      cached[readout]=value
     break
   if len(cached)==2:
    e=torch.from_numpy(cached['step_exp_all_history']);c=torch.from_numpy(cached['prefix_exp']);positions,starts=old.positions,old.starts
    print('REUSED_VERIFIED_POOLS',domain,part,layer,flush=True)
   else:
    # Frozen hidden states only; no detector is evaluated here.
    e,c,positions,starts=old.layer(layer,'cpu')
   np.save(root/(part+'.e.npy'),e.numpy());np.save(root/(part+'.c.npy'),c.numpy())
   maps[part]={'keys':list(old.keys),'positions':positions.tolist(),'starts':starts.tolist(),'pins':old.pins}
  save_json(marker,{'split_sha256':sha(HERE/'SPLIT.json'),'old':maps})
 return root

def features(data,layer,device):
 root=layer_cache(data.domain,layer);meta=rd(root/'READY.json')['old'];entries={}
 arrays={part:(np.load(root/(part+'.e.npy'),mmap_mode='r'),np.load(root/(part+'.c.npy'),mmap_mode='r')) for part in meta}
 for part,m in meta.items():
  for j,key in enumerate(m['keys']):entries[key]=(part,j)
 es=[];cs=[];positions=[];starts=[];cursor=0
 for row in data.records:
  ids=[f"{row['sample_id']}:{i}" for i in row['retained_original_step_ids']]
  refs=[entries[k] for k in ids];assert len({p for p,j in refs})==1
  part=refs[0][0];m=meta[part];indices=[j for p,j in refs];oldpos=np.asarray(m['positions'])[indices]
  begin=m['starts'][int(oldpos[0])];end=int(oldpos[-1])+1
  assert np.all(np.asarray(m['starts'])[oldpos]==begin)
  es.append(np.asarray(arrays[part][0][begin:end]));cs.append(np.asarray(arrays[part][1][indices]));positions.extend((oldpos-begin+cursor).tolist());starts.extend([cursor]*(end-begin));cursor+=end-begin
 return (torch.from_numpy(np.concatenate(es)).to(device),torch.from_numpy(np.concatenate(cs)).to(device),torch.tensor(positions,device=device),torch.tensor(starts,device=device))

def matrix(_root,rows,kind,layer,device):
 data=Dataset(rows[0]['_domain'],rows[0]['split']);x=features(data,layer,device)
 value=x[0][x[2]] if kind=='local_exp' else x[1]
 return F.normalize(value,dim=1)
stream.matrix=matrix

def fit_a2(domain,layer,out,train,val):
 device='cuda';tx=features(train,layer,device);vx=features(val,layer,device)
 torch.manual_seed(42);rng=torch.Generator().manual_seed(42);model=MemoryHeads(5120,'A2').to(device);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
 y,c=[torch.as_tensor(x,device=device) for x in (train.y,train.c)];best=None;start=1
 resume=out/'resume.pt'
 if resume.exists():
  saved=torch.load(resume,map_location=device,weights_only=False);assert saved['pins']==[train.pins,val.pins]
  model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
 for epoch in range(start,101):
  for ix in torch.randperm(len(y),generator=rng).split(256):
   ix=ix.to(device);opt.zero_grad(set_to_none=True);loss=objective(a2.forward(model,tx,ix),y[ix],c[ix],'ce');loss.backward();opt.step()
  p=a2.predict(model,vx);metrics=a2.val_stats(val,p)
  if best is None or a2.rank(metrics)>a2.rank(best['metrics']):
   best={'arm':'A2','domain':domain,'layer':layer,'epoch':epoch,'metrics':metrics}
   atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
   np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
  atomic_torch(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=[train.pins,val.pins]))
  print('EPOCH',domain,'A2',layer,epoch,metrics,flush=True)
  if epoch-best['epoch']>=10:break
 save_json(out/'DONE.json',dict(best,trained_epochs=epoch,checkpoint='best.pt',checkpoint_sha256=sha(out/'best.pt'),val_prediction_sha256=sha(out/'val.npz')))

def fit(domain,arm,layer):
 setup();out=ROOT/domain/arm/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
 with (out/'.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  if (out/'DONE.json').exists():return
  partition=ROOT/'LAYER_PARTITIONS.json'
  if partition.exists():
   owners=rd(partition);mine=os.environ['RANDOM622_SLOT']
   if layer not in owners['slots'][mine]:
    print('OWNERSHIP_TRANSFERRED_SKIP',domain,arm,layer,flush=True);return
  train,val=Dataset(domain,'train'),Dataset(domain,'val');assert not set(train.group)&set(val.group)
  if arm=='A2':fit_a2(domain,layer,out,train,val);return
  rows={p:[dict(r,_domain=domain) for r in Dataset(domain,p).records] for p in ['train','val']}
  args=SimpleNamespace(device='cuda',features='unused');config={'candidate_layers':[layer],'width':5120}
  original_metrics=stream.metrics;best_val=[None]
  def observe_val(y,scores,threshold):
   m=original_metrics(y,scores,threshold)
   if best_val[0] is None or (m['AUROC'],m['AP'])>best_val[0]:
    best_val[0]=(m['AUROC'],m['AP'])
    np.savez_compressed(out/'selected_val.npz',position_id=val.keys,scores=scores,y=y)
   return m
  stream.metrics=observe_val
  # The source chooses once over the entire 64-layer sweep. Parallel workers
  # must defer within-layer ties until that same global selection, rather than
  # aborting on a tied candidate that may never be the global winner.
  original_choose=stream.choose
  def summarize_layer(candidates):
   save_json(out/'observed_candidates.json',candidates)
   rank=max((r['AUROC'],r['AP']) for r in candidates)
   winners=[r for r in candidates if (r['AUROC'],r['AP'])==rank]
   if len(winners)==1:return original_choose(candidates)
   pinned=[dict(r,checkpoint_sha256=sha(out/r['path'])) for r in winners]
   return dict(layer=layer,AUROC=rank[0],AP=rank[1],path=None,
               checkpoint_status='VAL_TIE_DEFERRED_TO_ORIGINAL_GLOBAL_SELECTION',tied_candidates=pinned)
  stream.choose=summarize_layer
  if arm=='Streaming_step':selected=stream.fit_step(rows,config,args,out)
  else:
   step=rd(ROOT/domain/'Streaming_step/FROZEN.json');step=dict(step,path=str(ROOT/domain/'Streaming_step'/step['path']))
   selected=stream.fit_prefix(rows,config,args,out,step)
  save_json(out/'DONE.json',dict(selected,checkpoint_sha256=sha(out/selected['path']) if selected['path'] else None))

def finalize(domain,arm):
 setup();base=ROOT/domain/arm
 with (base/'.final.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (base/'TEST_COMPLETE.json').exists():return
  rows=[rd(base/f'layer_{l:02d}/DONE.json') for l in range(1,65)]
  if arm=='A2':selected=max(rows,key=lambda r:a2.rank(r['metrics']))
  else:
   best_rank=max((r['AUROC'],r['AP']) for r in rows)
   assert not any(r.get('checkpoint_status')=='STRICTLY_DOMINATED_TIE_NO_SELECTION' and (r['AUROC'],r['AP'])==best_rank for r in rows)
   candidates=[candidate for row in rows if row.get('checkpoint_status')!='STRICTLY_DOMINATED_TIE_NO_SELECTION' for candidate in row.get('tied_candidates',[row])]
   selected=stream.choose(candidates)
  selected=dict(selected);layer=selected['layer'];leaf=base/f'layer_{layer:02d}';name=selected.get('path','best.pt');selected['path']=str(Path(leaf.name)/name)
  if not (base/'FROZEN.json').exists():save_json(base/'FROZEN.json',dict(selected,split_sha256=sha(HERE/'SPLIT.json')))
  else:assert rd(base/'FROZEN.json')['checkpoint_sha256']==selected['checkpoint_sha256']
  checkpoint=base/selected['path'];assert sha(checkpoint)==selected['checkpoint_sha256']
  val=Dataset(domain,'val');test=Dataset(domain,'test')
  if arm=='A2':
   with np.load(leaf/'val.npz',allow_pickle=False) as v:
    assert v['position_id'].tolist()==val.keys.tolist();vp=v['probability'];vs=[vp[:,0],vp[:,:2].sum(1)]
  else:
   # Reuse the selected VAL observation; never run an extra VAL model replay.
   vpfile=leaf/'selected_val.npz'
   assert vpfile.exists(),'Selected VAL predictions must be retained during training'
   with np.load(vpfile,allow_pickle=False) as v:
    assert v['position_id'].tolist()==val.keys.tolist();vs=[v['scores']]
  thresholds=[stream.select_threshold(y,p) for y,p in zip([val.y,val.c] if arm=='A2' else [val.y if arm=='Streaming_step' else val.c],vs)]
  save_json(base/'VAL_THRESHOLDS.json',dict(thresholds=thresholds,selection=selected))
  # A Step teacher is needed before Prefix training, but evaluate TEST only once.
  marker=base/'TEST_STARTED.json'
  if marker.exists():raise RuntimeError('TEST started without completed receipt; inspect saved predictions before any retry')
  save_json(marker,dict(selection=selected,thresholds=thresholds,split_sha256=sha(HERE/'SPLIT.json')))
  if arm=='A2':
   net=MemoryHeads(5120,'A2').cuda();net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'));prob=a2.predict(net,features(test,layer,'cuda'));pred={'step':prob[:,0],'prefix':prob[:,:2].sum(1)}
  else:
   net=torch.nn.Linear(5120,1).cuda();net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'));kind='local_exp' if arm=='Streaming_step' else 'global_exp';pred={('step' if arm=='Streaming_step' else 'prefix'):stream.probabilities(net,matrix(None,[dict(r,_domain=domain) for r in test.records],kind,layer,'cuda'))}
  np.savez_compressed(base/'test.npz',position_id=test.keys,y=test.y,c=test.c,group=test.group,prior=test.prior,**pred)
  metrics={}
  for j,(level,p) in enumerate(pred.items()):
   y=test.y if level=='step' else test.c;metrics[level]=stream.evaluate_metrics(y,p,thresholds[j])
  save_json(base/'TEST_COMPLETE.json',dict(domain=domain,arm=arm,metrics=metrics,selection=selected,thresholds=thresholds,prediction_sha256=sha(base/'test.npz'),split_sha256=sha(HERE/'SPLIT.json')))
  print('TEST_COMPLETE',domain,arm,metrics,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','finalize']);p.add_argument('domain');p.add_argument('arm');p.add_argument('layer',type=int,nargs='?');args=p.parse_args()
 if args.action=='fit':fit(args.domain,args.arm,args.layer)
 else:finalize(args.domain,args.arm)
