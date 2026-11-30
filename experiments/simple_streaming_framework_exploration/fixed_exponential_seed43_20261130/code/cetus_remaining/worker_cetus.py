#!/usr/bin/env python3
"""Exact executed Simple Streaming worker; only Cetus RAW-input/environment binding."""
from pathlib import Path
import hashlib,json,os,sys,subprocess,time,resource
import numpy as np
import torch
W=Path(__file__).resolve().parent;C=json.loads((W/'CONFIG.json').read_text());R=Path(C['run']);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(C['split'])==C['split_SHA256']and sha(C['original_worker'])==C['original_worker_SHA256'];public=Path(C['matched_public_source']['worker_disk.py']['path']);assert sha(public)==C['matched_public_source']['worker_disk.py']['SHA256'];assert C['original_worker_SHA256']=='e0b2da4341f0ae3975525b79e6ca153807bc297d23221c9cf22712742d844b13'
s=public.read_text();old="BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')";assert s.count(old)==1;s=s.replace(old,'BASE=Path('+repr(str(Path(C['original_worker']).parent))+')');ns={'__name__':'matched_simple_streaming','__file__':str(public)};exec(compile(s,str(public),'exec'),ns);m=ns['m'];ns['ROOT']=R;ns['HERE']=Path(C['split']).parent;m.HERE=Path(C['split']).parent;m.ROOT=R/'checkpoints';m.SCRATCH=Path(C['scratch'])
# The executed NoMemoryHeads, objective, initialization and fit/finalize remain exact.
cache={};plan=json.loads(Path(C['split']).read_text());assert len(list(m.MemoryHeads(5120).parameters()))==4
transport=json.loads((W/'TRANSPORT.json').read_text())['transfer_command']
def read_exact(stream,view):
 n=0
 while n<len(view):
  size=stream.readinto(view[n:min(len(view),n+(8<<20))]);assert size,'Incomplete verified source transfer';n+=size

def features(data,layer,device):
 role='test'if data.part=='test'else'trainval';key=(data.domain,layer,role)
 if key not in cache:
  rec=C['source'][data.domain];allocated={n.split('.')[0]for n in Path(os.environ['PBS_NODEFILE']).read_text().split()};assert rec['host']in allocated
  rows=[r for part in(['train','val']if role=='trainval'else['test'])for r in plan['domains'][data.domain]['records']if r['split']==part];keys=[r['sample_id']+':'+str(i)for r in rows for i in r['retained_original_step_ids']];count=len(keys);arrays=[]
  helper=Path(C['matched_public_source']['worker_disk.py']['path']).parent/'cetus_remaining/send_retained.py';assert sha(helper)==sha(W/'send_retained.py')
  cmd=transport+['-F','/dev/null','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','GlobalKnownHostsFile=/opt/cetus_host_tools/ssh_known_hosts','-o','UserKnownHostsFile='+str(R/'reports/SSH_KNOWN_HOSTS'),'-o','ConnectTimeout=10',rec['host'],'env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','PBS_JOBID='+os.environ['PBS_JOBID'],'/shared/homes/u26487468/miniconda3/envs/tauq-e01/bin/python',str(helper),data.domain,str(layer),role]
  log=R/'logs'/('source_transfer.'+data.domain+'.L'+str(layer)+'.'+role+'.'+os.environ['PBS_JOBID']+'.log');start=time.time()
  with log.open('ab')as err:
   p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err);header=json.loads(p.stdout.readline());assert header['domain']==data.domain and header['n']==count and header['layer']==layer and header['source_manifest_SHA256']==rec['manifest_SHA256'];assert header['position_digest']==hashlib.sha256(json.dumps(keys).encode()).hexdigest()
   for name in ['local.npy','global.npy']:
    a=np.empty((count,5120),np.float32);read_exact(p.stdout,memoryview(a).cast('B'));assert np.isfinite(a).all();arrays.append(a)
   assert not p.stdout.read(1);assert p.wait()==0,'Source SHA/transfer failed'
  cache[key]=(arrays,sum(len(r['retained_original_step_ids'])for r in rows if r['split']=='train'))
  m.save_json(R/'reports'/('TRANSFER.'+data.domain+'.L'+str(layer)+'.'+role+'.json'),dict(header,elapsed_seconds=time.time()-start,bytes=count*5120*8,backbone_forward=False,normalization='none',retained_for_compute_node_transfer=True))
 arrays,ntrain=cache[key];begin=0 if data.part in['train','test']else ntrain;end=begin+len(data.keys);e,c=[torch.from_numpy(a[begin:end]).to(device)for a in arrays];assert e.shape==c.shape==(len(data.keys),5120);ix=torch.arange(len(c),device=device)
 if data.part in['val','test']:cache.pop(key)
 return e,c,ix,ix
m.features=features
if __name__=='__main__':
 action=sys.argv[1]
 if action=='gate':ns['gate']()
 elif action=='fit':m.fit(sys.argv[2],'A2',int(sys.argv[3]))
 elif action=='finalize':m.finalize(sys.argv[2],'A2')
 else:raise ValueError(action)
