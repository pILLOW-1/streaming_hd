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
 pending=deque();at=0;reserved=0;budget=256*2**20
 with ThreadPoolExecutor(max_workers=4)as pool:
  while at<len(rows)or pending:
   while at<len(rows)and len(pending)<4:
    row=rows[at];size=source[row['sample_id']][4]*5120*2
    if pending and reserved+size>budget:break
    pending.append((row,size,pool.submit(read_row,row,source)));reserved+=size;at+=1
   row,size,job=pending.popleft();bits=job.result();reserved-=size;yield row,bits;del bits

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
  self.copy_bytes=size;self.gpu_count=min(total,((2 if domain=='Logic' else int(os.environ.get('REPROBE_SCIENCE_GPU_GIB','8')) if domain=='Science' else 8)*2**30)//(5120*2));self.gpu_bank=torch.empty((self.gpu_count,5120),device='cuda',dtype=torch.bfloat16)
  self.cpu_bank=np.empty((total-self.gpu_count,5120),dtype=np.uint16);self.spans={};self.prefix={};self.offsets={};cursor=0;clock=time.time();source_hash=hashlib.sha256()
  for part,d in self.data.items():
   self.prefix[part]=torch.empty((len(d.y),5120),device='cuda',dtype=torch.float32);bounds=[];retained=[0];position=0
   for row,loaded_bits in prefetched(d.records,source):
    path,offset,origin,spans,length=source[row['sample_id']];bits=loaded_bits
    source_hash.update(memoryview(bits).cast('B'));cut=min(length,max(0,self.gpu_count-cursor))
    if cut:self.gpu_bank[cursor:cursor+cut].copy_(torch.from_numpy(bits[:cut].view(np.int16)).view(torch.bfloat16))
    if cut<length:self.cpu_bank[cursor+cut-self.gpu_count:cursor+length-self.gpu_count]=bits[cut:]
    wide=bits.astype(np.uint32);np.left_shift(wide,16,out=wide);visible=wide.view(np.float32);assert np.isfinite(visible).all();ids=row['retained_original_step_ids'];chosen=[spans[i]for i in ids]
    prefix=pools(visible,chosen,origin,('prefix_exp',))['prefix_exp'];self.prefix[part][position:position+len(ids)].copy_(torch.from_numpy(prefix));position+=len(ids)
    bounds.extend((cursor+a-origin,cursor+b-origin)for a,b in chosen);retained.append(retained[-1]+len(ids));cursor+=length;del visible,wide,bits,loaded_bits,prefix
   self.spans[part]=bounds;self.offsets[part]=np.asarray(retained);assert len(bounds)==len(d.y)==position;print('INPUT_READY',domain,layer,part,'positions',len(bounds),'seconds',time.time()-clock,flush=True)
  assert cursor==total;h=hashlib.sha256()
  for a in range(0,self.gpu_count,4096):h.update(self.gpu_bank[a:min(a+4096,self.gpu_count)].cpu().view(torch.int16).numpy().view(np.uint16).tobytes())
  for a in range(0,len(self.cpu_bank),4096):h.update(memoryview(self.cpu_bank[a:a+4096]).cast('B'))
  assert h.hexdigest()==source_hash.hexdigest();self.proof.append(dict(task_private_hybrid_memory_copy=True,bytes=size,GPU_bytes=self.gpu_count*5120*2,CPU_bytes=self.cpu_bank.nbytes,SHA256=h.hexdigest(),full_bitwise_copy_hash=True,originals_retained=True))
 def microbatches(self,part,indices):
  order=sorted([int(i)for i in indices],key=lambda i:(self.spans[part][i][1]-self.spans[part][i][0],i));group=[];width=0
  for i in order:
   n=self.spans[part][i][1]-self.spans[part][i][0];new=max(width,n)
   if group and(len(group)>=64 or(len(group)+1)*new>8192 or(len(group)+1)*new*new>4194304):yield group;group=[];width=0
   group.append(i);width=max(width,n)
  if group:yield group
 def forward(self,net,part,indices):
  lengths=[self.spans[part][i][1]-self.spans[part][i][0]for i in indices];width=max(lengths);tokens=torch.zeros((len(indices),width,5120),device='cuda',dtype=torch.bfloat16);cpu_rows=[]
  for j,i in enumerate(indices):
   a,b=self.spans[part][i];n=min(b,self.gpu_count)-a
   if n>0:tokens[j,:n].copy_(self.gpu_bank[a:a+n])
   if b>self.gpu_count:cpu_rows.append((j,max(a,self.gpu_count),b,a))
  if cpu_rows:
   host=torch.zeros((len(cpu_rows),width,5120),dtype=torch.bfloat16,pin_memory=True);bits=host.view(torch.int16).numpy().view(np.uint16)
   for k,(j,a,b,start)in enumerate(cpu_rows):bits[k,a-start:b-start]=self.cpu_bank[a-self.gpu_count:b-self.gpu_count]
   moved=host.cuda(non_blocking=True)
   for k,(j,a,b,start)in enumerate(cpu_rows):tokens[j,a-start:b-start].copy_(moved[k,a-start:b-start])
  lens=torch.as_tensor(lengths,device='cuda',dtype=torch.long)
  with torch.autocast('cuda',dtype=torch.bfloat16):q=net.step_logits(tokens,lens)
  ids=torch.as_tensor(indices,device='cuda');return net.log_probabilities(q,self.prefix[part][ids])
 def cleanup(self):
  self.gpu_bank=None;self.cpu_bank=None
