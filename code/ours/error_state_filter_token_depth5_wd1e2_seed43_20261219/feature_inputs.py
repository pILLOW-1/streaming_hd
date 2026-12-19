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
import tempfile
from retained_history import select_retained

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return json.loads(Path(p).read_text())

def read_row(row,source):
 import mmap
 path,offset,origin,spans,length=source[row['sample_id']];bits=np.empty((length,5120),np.uint16)
 fd=os.open(path,os.O_RDONLY|os.O_DIRECT)
 try:
  for a in range(0,length,1024):
   b=min(a+1024,length);wanted=(b-a)*5120*2;position=offset+a*5120*2;aligned=position//4096*4096;delta=position-aligned;size=((delta+wanted+4095)//4096)*4096
   with mmap.mmap(-1,size)as buf:
    n=os.preadv(fd,[buf],aligned);assert n>=delta+wanted,'Truncated direct BF16 input';bits[a:b]=np.frombuffer(buf,dtype='<u2',count=(b-a)*5120,offset=delta).reshape(b-a,5120)
 finally:os.close(fd)
 return bits

def prefetched(rows,source):
 from concurrent.futures import ThreadPoolExecutor
 from collections import deque
 largest=max(source[r['sample_id']][4]*5120*2 for r in rows)
 count=max(1,min(18,(3200*2**20)//max(1,largest)));it=iter(rows);pending=deque()
 with ThreadPoolExecutor(max_workers=count)as pool:
  for _ in range(count):
   row=next(it,None)
   if row is not None:pending.append((row,pool.submit(read_row,row,source)))
  while pending:
   row,job=pending.popleft();bits=job.result();yield row,bits
   row=next(it,None)
   if row is not None:pending.append((row,pool.submit(read_row,row,source)))

class Inputs:
 def __init__(self,domain,layer,parts):
  assert sha(HERE/'SPLIT.json')==rd(HERE/'config.json')['split_sha256']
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

  self.cache=tempfile.TemporaryDirectory(prefix='learnable_tokens_',dir='/tmp')
  bank_path=Path(self.cache.name)/'retained.bin'
  blocks={}; position=0; source_hash=hashlib.sha256()
  with bank_path.open('xb') as out:
   for part,d in self.data.items():
    for row,bits in prefetched(d.records,source):
     sid=row['sample_id'];path,offset,origin,spans,length=source[sid]
     chosen=select_retained(spans,row['retained_original_step_ids'])
     lengths=[];start=position
     for left,right in chosen:
      left,right=int(left)-origin,int(right)-origin
      assert 0<=left<right<=len(bits)
      block=memoryview(bits[left:right]).cast('B')
      out.write(block);source_hash.update(block);lengths.append(right-left);position+=right-left
     assert len(lengths)==len(row['prefix_hallucination'])==len(row['step_hallucination'])
     blocks[sid]=(start,position,lengths)
    print('CACHED_RETAINED',domain,layer,part,position,flush=True)
  assert bank_path.stat().st_size==position*5120*2
  with bank_path.open('rb') as stream:
   copy_hash=hashlib.sha256()
   for piece in iter(lambda:stream.read(8<<20),b''):copy_hash.update(piece)
   assert copy_hash.hexdigest()==source_hash.hexdigest()
  self.bank=np.memmap(bank_path,dtype='<u2',mode='r',shape=(position,5120))
  self.rows={}
  for part,d in self.data.items():
   self.rows[part]=[(self.bank[a:b],sizes) for row in d.records for a,b,sizes in [blocks[row['sample_id']]]]
   assert sum(len(sizes) for _,sizes in self.rows[part])==len(d.y)
  self.proof.append(dict(retained_source_sha256=source_hash.hexdigest(),retained_tokens=position))
