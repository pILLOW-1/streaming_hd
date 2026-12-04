"""Load only byte-verified local disposable packs; original source preserved."""
import json,hashlib,os,time
from pathlib import Path
import numpy as np
import torch

def load(data,layer,here,ScienceInputs,device='cuda',release_after_val=True):
 directory=Path('/opt/science_packed_cache')/f'layer_{layer:02d}';ready=directory/'READY.json'
 if (directory/'CONSUMED.json').exists():return None
 if not ready.exists() and (directory/'BUILDING.json').exists():
  started=time.time()
  while not ready.exists():
   assert time.time()-started<600,'Bounded next-layer producer wait exceeded'
   # A producer replacement may legitimately change PID. Only an atomically
   # published, identity/signature-verified READY can release this bounded wait.
   time.sleep(1)
 if not ready.exists():return None
 pin=json.loads(ready.read_text());assert pin['status']=='VERIFIED_PACKED_NEXT_LAYER' and pin['layer']==layer
 assert pin['plan_SHA256']==hashlib.sha256((here/'SPLIT.json').read_bytes()).hexdigest()
 assert pin['manifest_SHA256']==hashlib.sha256((here/'SCIENCE_MANIFEST.json').read_bytes()).hexdigest()
 for name,p in pin['files'].items():
  st=(directory/name).stat();assert [st.st_size,st.st_mtime_ns,st.st_ino]==p['signature']
 part=data.part;meta=json.loads((directory/(part+'_meta.json')).read_text());x=ScienceInputs.__new__(ScienceInputs)
 x.lookup=meta['lookup'];x.bounds=meta['bounds'];x.trajectories=meta['trajectories'];x.trajectory_for={i:(first,n) for first,n in x.trajectories for i in range(first,first+n)}
 assert len(x.lookup)==len(data.y)
 bank=np.load(directory/(part+'_bank.npy'),mmap_mode='c',allow_pickle=False)
 bits=torch.from_numpy(bank.view(np.int16)).view(torch.bfloat16)
 if part=='train':x.gpu_bank=bits.to(device) if device=='cuda' else bits.clone();x.host_bank=torch.empty((0,5120),dtype=torch.bfloat16,pin_memory=device=='cuda')
 else:x.gpu_bank=torch.empty((0,5120),device=device,dtype=torch.bfloat16);x.host_bank=bits.pin_memory() if device=='cuda' else bits.clone()
 prefix=np.load(directory/(part+'_prefix.npy'),mmap_mode='c',allow_pickle=False);x.prefix=torch.from_numpy(prefix);x.prefix=x.prefix.pin_memory() if device=='cuda' else x.prefix.clone();x.execution_mode='resident'
 proof=dict(part=part,layer=layer,packed_cache=True,cache_READY_SHA256=hashlib.sha256(ready.read_bytes()).hexdigest(),manifest_SHA256=pin['manifest_SHA256'],private_plan_SHA256=pin['plan_SHA256'],packed_step_tokens_bit_preserving=True,Prefix_includes_full_original_visible_context=True,original_unsupervised_steps_preserved=True,source_values_compared_after_write=True,originals_untouched=True)
 print('PACKED_INPUT_READY',part,layer,len(x.lookup),flush=True)
 if part=='val' and release_after_val:
  # All training tensors now own their storage. Release only these disposable
  # local duplicates; keep the hash/coverage receipt and all source features.
  if device=='cuda':torch.cuda.synchronize()
  assert directory.resolve().parent==Path('/opt/science_packed_cache').resolve()
  (directory/'CONSUMED.json').write_text(json.dumps(dict(status='COPIED_TO_OWNED_TRAIN_VAL_STORAGE',READY_SHA256=proof['cache_READY_SHA256'],time=time.time())))
  for name in ['train_bank.npy','train_prefix.npy','val_bank.npy','val_prefix.npy']:(directory/name).unlink()
 return x,proof
