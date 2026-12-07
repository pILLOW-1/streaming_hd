"""One bounded bit-preserving local layer copy; immutable original sources retained."""
import os,json,time,hashlib,importlib.util,shutil
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
import sys
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'a2_original'))
spec=importlib.util.spec_from_file_location('native_reprobe_source',BASE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.HERE=HERE
from pooling import pools

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return json.loads(Path(p).read_text())

class Inputs:
 def __init__(self,domain,layer,parts):
  self.domain=domain;self.data={p:m.Dataset(domain,p)for p in parts};self.proof=[];wanted={r['sample_id']for d in self.data.values()for r in d.records};source={};handles=[]
  if domain=='Science':
   base=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');manifest=rd(base/'SCIENCE_MANIFEST.json');close=rd(base/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
   from source_cache import get_cache
   identities=get_cache(sha(base/'SCIENCE_MANIFEST.json'));pins={x['sample_id']:x for x in manifest['files']};root=Path(close['destination']);self.proof=[dict(manifest_SHA256=sha(base/'SCIENCE_MANIFEST.json'),originals_retained=True)]
   for d in self.data.values():
    for row in d.records:
     pin=pins[row['sample_id']];path=root/pin['relative_path'];st=path.stat();sig=identities[row['sample_id']]['verified'];assert sig['status']=='verified'and sig['SHA256']==pin['SHA256']and[st.st_size,st.st_mtime_ns,st.st_ino]==sig['signature'][:3];assert row['native_input_SHA256']==pin['native_input_SHA256']
     length=row['all_spans'][max(row['retained_original_step_ids'])][1]-row['origin'];offset=identities[row['sample_id']]['data_offset']+(layer-1)*pin['shape'][1]*5120*2
     source[row['sample_id']]=(path,offset,row['origin'],row['all_spans'],length)
  else:
   for oldpart in ['train','val','test']:
    old=m.old_data(domain,oldpart);name=f'layer_{layer:02d}/reasoning_answer.bf16.npy';path=old.root/name;pin=old.receipt['files'][name];assert pin['layer']==layer and path.stat().st_size==pin['bytes']
    raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2')and raw.shape==(old.receipt['tokens'],5120);header=raw.offset;raw._mmap.close()
    for offset,origin,spans,history,slots,steps in old.history:
     sid=str(old.keys[slots.start]).rsplit(':',1)[0]
     if sid in wanted:source[sid]=(path,header+offset*5120*2,origin,spans,spans[max(steps)][1]-origin)
    self.proof.append(dict(old_split=oldpart,source=str(path),bytes=path.stat().st_size,pins=old.pins))
  assert set(source)==wanted
  rows=[r for d in self.data.values()for r in d.records];total=sum(source[r['sample_id']][4]for r in rows);self.tokens_count=total;size=total*5120*2
  parent=Path('/tmp/reprobe_layer_copies');parent.mkdir(exist_ok=True);self.cache=parent/(domain+'_'+str(layer)+'_'+str(os.getpid()));self.cache.mkdir();self.copy_path=self.cache/'tokens.bf16.bin'
  assert shutil.disk_usage(parent).free>size+8*2**30,'Insufficient task-local copy space; preserve original source'
  output=self.copy_path.open('wb',buffering=8<<20);pending=0
  self.spans={};self.prefix={};self.offsets={};cursor=0;clock=time.time();source_hash=hashlib.sha256()
  for part,d in self.data.items():
   prefix=[];bounds=[];retained=[0]
   for row in d.records:
    path,offset,origin,spans,length=source[row['sample_id']]
    # A bounded explicit read avoids remote mmap page-fault amplification.
    bits=np.empty((length,5120),np.uint16)
    with path.open('rb',buffering=0)as f:
     f.seek(offset)
     for a in range(0,length,1024):
      b=min(a+1024,length);blob=f.read((b-a)*5120*2);assert len(blob)==(b-a)*5120*2;bits[a:b]=np.frombuffer(blob,dtype='<u2').reshape(b-a,5120)
    output.write(memoryview(bits).cast('B'));source_hash.update(memoryview(bits).cast('B'));pending+=bits.nbytes
    if pending>=256<<20:output.flush();os.fdatasync(output.fileno());pending=0
    visible=(bits.astype(np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all();ids=row['retained_original_step_ids'];chosen=[spans[i]for i in ids]
    prefix.append(pools(visible,chosen,origin,('prefix_exp',))['prefix_exp'])
    bounds.extend((cursor+a-origin,cursor+b-origin)for a,b in chosen);retained.append(retained[-1]+len(ids));cursor+=length
   self.spans[part]=bounds;self.offsets[part]=np.asarray(retained);self.prefix[part]=torch.from_numpy(np.concatenate(prefix)).cuda()
   assert len(bounds)==len(d.y);print('INPUT_READY',domain,layer,part,'positions',len(bounds),'seconds',time.time()-clock,flush=True)
  assert cursor==total;output.flush();os.fdatasync(output.fileno());output.close();assert self.copy_path.stat().st_size==size;self.bank=np.memmap(self.copy_path,mode='r',dtype='<u2',shape=(total,5120))
  # Verify the local full layer copy without exporting data.
  h=hashlib.sha256()
  with self.copy_path.open('rb')as f:
   for blob in iter(lambda:f.read(8<<20),b''):h.update(blob)
  assert h.hexdigest()==source_hash.hexdigest();self.proof.append(dict(task_private_container_copy=True,bytes=size,SHA256=h.hexdigest(),bounded_copy_exact=True,originals_retained=True))
 def microbatches(self,part,indices):
  order=sorted([int(i)for i in indices],key=lambda i:(self.spans[part][i][1]-self.spans[part][i][0],i));group=[];width=0
  for i in order:
   n=self.spans[part][i][1]-self.spans[part][i][0];new=max(width,n)
   if group and(len(group)>=64 or(len(group)+1)*new>8192 or(len(group)+1)*new*new>4194304):yield group;group=[];width=0
   group.append(i);width=max(width,n)
  if group:yield group
 def forward(self,net,part,indices):
  lengths=[self.spans[part][i][1]-self.spans[part][i][0]for i in indices];width=max(lengths)
  host=torch.zeros((len(indices),width,5120),dtype=torch.bfloat16,pin_memory=True);bits=host.view(torch.int16).numpy().view(np.uint16)
  for j,i in enumerate(indices):
   a,b=self.spans[part][i];bits[j,:b-a]=self.bank[a:b]
  tokens=host.cuda(non_blocking=True);lens=torch.as_tensor(lengths,device='cuda',dtype=torch.long)
  with torch.autocast('cuda',dtype=torch.bfloat16):q=net.step_logits(tokens,lens)
  ids=torch.as_tensor(indices,device='cuda');return net.log_probabilities(q,self.prefix[part][ids])
 def cleanup(self):
  # Only task-private ephemeral copies; immutable original network features survive.
  if getattr(self,'bank',None)is not None:self.bank._mmap.close();self.bank=None
  p=self.cache.resolve();root=Path('/tmp/reprobe_layer_copies').resolve();assert p.parent==root and not p.is_symlink();shutil.rmtree(p)
