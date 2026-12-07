"""Selected accepted Streaming/SAPLMA TRAIN-only CPU evaluation, no fitting."""
from pathlib import Path
import json,hashlib,os,sys,importlib.util,fcntl,ast,time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import os
PRIVATE_CONFIG=Path(os.environ['BASELINE_SPLIT_CONFIG']).resolve();W=PRIVATE_CONFIG.parent;cfg=json.loads(PRIVATE_CONFIG.read_text());R=Path(cfg['run']);torch.set_num_threads(2)
def rd(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def rows(domain,part):return[r for r in rd(cfg['split'])['domains'][domain]['records']if r['split']==part]
def positions(records):return[r['sample_id']+':'+str(i)for r in records for i in r['retained_original_step_ids']]
def make(cell):
 assert sha(cell['checkpoint'])==cell['checkpoint_SHA256'];saved=torch.load(cell['checkpoint'],map_location='cpu',weights_only=False)
 if cell['method']=='SAPLMA':
  assert sha(cfg['saplma_kernel'])==cfg['saplma_kernel_SHA256'];spec=importlib.util.spec_from_file_location('original_saplma',cfg['saplma_kernel']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);net=module.SAPLMA(5120);assert not saved['options'].get('normalize') and saved['options'].get('sigmoid',True);state=saved['state_dict']
 else:net=torch.nn.Linear(5120,1);state=saved
 net.load_state_dict(state,strict=True);net.eval();assert all(not m.training for m in net.modules());return net
@torch.inference_mode()
def score(net,x,method):
 assert x.dtype==torch.float32 and x.ndim==2 and x.shape[1]==5120 and torch.isfinite(x).all()
 if method=='Streaming':x=F.normalize(x,p=2,dim=1,eps=1e-12)
 return torch.sigmoid(net(x).flatten()).numpy()
@torch.inference_mode()
def gate():
 assert sha(cfg['split'])==cfg['split_SHA256'];results=[]
 for cell in cfg['cells']:
  net=make(cell);torch.manual_seed(42);x=torch.randn(13,5120);got=score(net,x,cell['method']);use=F.normalize(x,dim=1)if cell['method']=='Streaming'else x;np.testing.assert_array_equal(got,torch.sigmoid(net(use).flatten()).numpy());assert sha(cell['checkpoint'])==cell['checkpoint_SHA256'];results.append(cell['id'])
 # Explicit float64 rank accumulation is required by installed scipy float32 ranks.
 x=np.asarray([.1,.1,.2,.4,.9],dtype=np.float32);y=np.asarray([0,1,1,0,1]);n1=int(y.sum());n0=len(y)-n1;a=(rankdata(x)[y==1].sum(dtype=np.float64)-n1*(n1+1)/2)/(n1*n0);assert abs(a-roc_auc_score(y,x.astype(np.float64)))<1e-12
 save(R/'reports'/('CPU_GATE.'+os.environ['PBS_JOBID']+'.json'),{'status':'PASS_ALL18_CURRENT_CHECKPOINTS_ORIGINAL_EVAL_NORMALIZATION_SYNTHETIC_CPU_AND_FLOAT64_RANKS','cells':results,'actual_TRAIN_VAL_TEST_forward_calls':0,'training':False});print('BASELINE_SPLIT_CPU_GATE_PASS',flush=True)
def pool_batches(cell):
 s=cell['source'];base=Path(s['root']);ready=rd(base/'READY.json');assert sha(s['receipt'])==s['receipt_SHA256'];receipt=rd(s['receipt']);assert all(ready[k]==receipt[k]for k in ['domain','layer','role','position_digest','positions','SHA256','source_proof']);expected=positions(rows(cell['domain'],'train'))+positions(rows(cell['domain'],'val'));assert hashlib.sha256(json.dumps(expected).encode()).hexdigest()==ready['position_digest'];assert len(expected)==ready['positions']
 path=base/(s['readout']+'.raw');assert path.stat().st_size==ready['bytes_each']and sha(path)==ready['SHA256'][s['readout']];n=len(positions(rows(cell['domain'],'train')))
 with path.open('rb')as handle:
  for i in range(0,n,2048):
   size=min(2048,n-i)*5120*4;b=handle.read(size);assert len(b)==size;yield np.frombuffer(b,dtype=np.float32).reshape(-1,5120).copy()
def endpoint_batches(cell):
 s=cell['source'];root=Path(s['root']);config=rd(root/s['config_name']);assert config['assignment_SHA256']==cfg['split_SHA256'];assert sha(s['producer_source'])==s['producer_source_SHA256'];records=rows(cell['domain'],'train');legacy=config['legacy'];lookups={};opened={};layer=cell['selection']['layer']
 for j,b in enumerate(legacy):
  path=Path(b['local_positions']);assert sha(path)==b['positions_SHA256'];pos=rd(path);assert len(set(pos))==len(pos);lookups[j]={k:i for i,k in enumerate(pos)}
 native={}
 for part in ['train','val','test']:
  for line in(Path(s['native_root'])/cell['domain']/(part+'.native.jsonl')).open():
   n=json.loads(line);native[n['sample_id']]=n
 for row in records:
  ids=[row['sample_id']+':'+str(i)for i in row['retained_original_step_ids']];j=next((j for j,b in enumerate(legacy)if all(f'layer_{layer}/{m}.npy'in b['files']for m in ['saplma','global_mean'])and all(k in lookups[j]for k in ids)),None)
  if j is None:
   p=root/'missing_compact'/row['sample_id']/f'L{layer}.saplma.npy';proof=rd(p.parent/f'L{layer}.json');assert proof['sample_id']==row['sample_id']and proof['retained_original_step_ids']==row['retained_original_step_ids']and proof['token_input_SHA256']==native[row['sample_id']]['token_input_SHA256'];assert sha(p)==proof['files']['saplma'];x=np.load(p,mmap_mode='r');assert x.shape==(len(ids),5120)and x.dtype==np.float32
  else:
   if j not in opened:
    p=root/'legacy'/str(j)/f'layer_{layer}/saplma.npy';assert sha(p)==legacy[j]['files'][f'layer_{layer}/saplma.npy']['SHA256'];opened[j]=np.load(p,mmap_mode='r')
   x=opened[j][[lookups[j][k]for k in ids]]
  for begin in range(0,len(x),2048):yield np.array(x[begin:begin+2048],dtype=np.float32,copy=True)
  if j is None:x._mmap.close()
 for x in opened.values():x._mmap.close()
@torch.inference_mode()
def infer(group):
 assert sha(cfg['split'])==cfg['split_SHA256'];g=cfg['groups'][group];assert os.uname().nodename.split('.')[0]==g['host'];chosen=[c for c in cfg['cells']if c['id']in g['cells']]
 for cell in chosen:
  out=R/'predictions'/(cell['id']+'.TRAIN.npz');result=R/'result'/(cell['id']+'.json')
  with(R/'reports'/(cell['id']+'.lock')).open('a')as guard:
   fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
   if result.exists():assert rd(result)['status']=='INDEPENDENT_TRAIN_SAVED_PREDICTIONS_ACCEPTED';continue
   started=time.time();records=rows(cell['domain'],'train');ids=np.asarray(positions(records));y=np.asarray([v for r in records for v in r[cell['level']+'_hallucination']],dtype=np.int64)
   if not out.exists():
    net=make(cell);batcher=pool_batches if cell['method']=='Streaming'else endpoint_batches;scores=[]
    for x in batcher(cell):scores.append(score(net,torch.from_numpy(x),cell['method']))
    values=np.concatenate(scores);assert len(values)==len(ids)==len(y)and np.isfinite(values).all();assert sha(cell['checkpoint'])==cell['checkpoint_SHA256'];q=out.with_suffix('.pending.npz');np.savez_compressed(q,position_id=ids,y=y,scores=values);q.replace(out);save(R/'reports'/(cell['id']+'.PRODUCER.json'),{'checkpoint_SHA256':cell['checkpoint_SHA256'],'prediction_SHA256':sha(out),'PBS':os.environ['PBS_JOBID'],'positions':len(ids),'seconds':time.time()-started,'TRAIN_only':True,'VAL_TEST_forward_calls':0,'source':cell['source']})
  print('TRAIN_SAVED',cell['id'],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='infer':infer(sys.argv[2])
