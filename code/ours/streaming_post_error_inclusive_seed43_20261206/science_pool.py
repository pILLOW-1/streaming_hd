"""Same FP32 e/c equations, per-trajectory writes instead of full-bank duplication."""
from pathlib import Path
import json,hashlib,gc,time,shutil,os
import numpy as np
def build(api,domain,layer,parts,leaf):
 base=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');manifest=api.rd(base/'SCIENCE_MANIFEST.json');close=api.rd(base/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
 pins={r['sample_id']:r for r in manifest['files']};source=Path(close['destination']);verified=Path('/workspace/.science_copy_control_20261203/verified')
 for part in parts:
  local=Path('/tmp/stream_postinc_pool')/f'layer_{layer:02d}';local.mkdir(parents=True,exist_ok=True)
  rows=api.rows(domain,part);n=sum(len(r['retained_original_step_ids'])for r in rows);files={};arrays={};cursor=0
  for kind in ['e','c']:arrays[kind]=np.lib.format.open_memmap(local/(part+'.'+kind+'.npy'),mode='w+',dtype=np.float32,shape=(n,5120))
  for ri,row in enumerate(rows):
   pin=pins[row['sample_id']];p=source/pin['relative_path'];before=p.stat();v=api.rd(verified/(row['sample_id']+'.json'))
   assert v['status']=='verified'and v['SHA256']==pin['SHA256']and[before.st_size,before.st_mtime_ns,before.st_ino]==v['signature'][:3]
   assert row['native_input_SHA256']==pin['native_input_SHA256'];raw=np.load(p,mmap_mode='r',allow_pickle=False);assert list(raw.shape)==pin['shape']and raw.dtype==np.dtype('<u2')
   ids=row['retained_original_step_ids'];spans=[row['all_spans'][i]for i in ids];end=spans[-1][1]-row['origin'];visible=(np.array(raw[layer-1,:end],dtype=np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all()
   out=api.raw.pools(visible,spans,row['origin'],('step_exp','prefix_exp'));length=len(ids)
   arrays['e'][cursor:cursor+length]=out['step_exp'];arrays['c'][cursor:cursor+length]=out['prefix_exp'];cursor+=length
   raw._mmap.close();after=p.stat();assert(before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
   del visible,raw,out
   if ri%20==0:api.save(leaf/(part+'.BUILD_PROGRESS.json'),dict(rows=ri+1,total_rows=len(rows),positions=cursor,total_positions=n,time=time.time(),builder='per_trajectory_same_pooling'))
  assert cursor==n
  for kind,a in arrays.items():
   a.flush();a._mmap.close();p=leaf/(part+'.'+kind+'.npy');src=local/(part+'.'+kind+'.npy');tmp=p.with_suffix('.copying');expected=api.sha(src);shutil.copyfile(src,tmp);assert tmp.stat().st_size==src.stat().st_size and api.sha(tmp)==expected;tmp.replace(p);files[kind]=dict(bytes=p.stat().st_size,SHA256=expected,shape=[n,5120]);src.unlink()
  api.save(leaf/(part+'.READY.json'),dict(split_SHA256=api.sha(api.HERE/'SPLIT.json'),positions_SHA256=hashlib.sha256(json.dumps(api.keys(rows).tolist()).encode()).hexdigest(),positions=n,files=files,source_pins=[dict(manifest_sha256=api.sha(base/'SCIENCE_MANIFEST.json'),acceptance_sha256=api.sha(base/'COPY_ACCEPTANCE.json'),originals_retained=True)],full_causal_history=True,mask='first confirmed Step1 inclusive and all later valid positions',builder='container_disk_streamed_bitwise_same_pooling'))

def gate(api):
 # An actual already-accepted source trajectory, compared with the existing bank.
 d='Science';layer=1;part='val';row=api.rows(d,part)[0];base=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');mf=api.rd(base/'SCIENCE_MANIFEST.json');pin=next(r for r in mf['files']if r['sample_id']==row['sample_id']);source=Path(api.rd(base/'COPY_CLOSEOUT.json')['destination']);raw=np.load(source/pin['relative_path'],mmap_mode='r',allow_pickle=False)
 ids=row['retained_original_step_ids'];spans=[row['all_spans'][i]for i in ids];end=spans[-1][1]-row['origin'];visible=(np.array(raw[layer-1,:end],dtype=np.uint32)<<16).view(np.float32)
 old=api.raw.pools(visible,spans,row['origin'],('last_token','step_exp','prefix_exp'));new=api.raw.pools(visible,spans,row['origin'],('step_exp','prefix_exp'))
 for kind,k in [('e','step_exp'),('c','prefix_exp')]:
  assert np.array_equal(new[k],old[k]);cache=np.load(api.ROOT/'features'/d/f'layer_{layer:02d}'/(part+'.'+kind+'.npy'),mmap_mode='r',allow_pickle=False);assert np.array_equal(new[k],cache[:len(ids)])
 raw._mmap.close();api.save(api.ROOT/'reports/SCIENCE_STREAMED_POOL_GATE.json',dict(status='PASS',actual_trajectory=True,positions=len(ids),bitwise_e=True,bitwise_c=True,matched_existing_bank=True,full_causal_prefix=True,new_model_inference=False))
