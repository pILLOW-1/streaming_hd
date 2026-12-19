"""Node-local immutable Science header/receipt cache, raw source unchanged."""
from pathlib import Path
import json,hashlib,os,time,concurrent.futures
import numpy as np
BASE=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203')
LOCAL=Path('/tmp/block_source_identity')
ROOT=Path('/workspace/qwen_relation/results/error_state_filter_residual_self_attention64_wd1e2_seed43_20261219')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get_cache(manifest_sha):
 p=LOCAL/(manifest_sha+'.json');v=json.loads(p.read_text());assert v['manifest_sha256']==manifest_sha and v['host']==os.environ['HOSTNAME'];return v['files']
def build(slot):
 start=time.time();manifest=json.loads((BASE/'SCIENCE_MANIFEST.json').read_text());h=digest(BASE/'SCIENCE_MANIFEST.json');close=json.loads((BASE/'COPY_CLOSEOUT.json').read_text());assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED';source=Path(close['destination']);verified=Path('/workspace/.science_copy_control_20261203/verified')
 def one(pin):
  p=source/pin['relative_path'];stat=p.stat();v=json.loads((verified/(pin['sample_id']+'.json')).read_text());assert v['status']=='verified'and v['SHA256']==pin['SHA256']and[stat.st_size,stat.st_mtime_ns,stat.st_ino]==v['signature'][:3]
  with p.open('rb')as f:
   version=np.lib.format.read_magic(f);assert version in [(1,0),(2,0)];reader=np.lib.format.read_array_header_1_0 if version==(1,0)else np.lib.format.read_array_header_2_0;shape,fortran,dtype=reader(f);offset=f.tell()
  assert not fortran and list(shape)==pin['shape']and dtype==np.dtype('<u2')and offset+int(np.prod(shape))*2==stat.st_size
  return pin['sample_id'],dict(verified=v,data_offset=offset)
 with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool:items=dict(pool.map(one,manifest['files']))
 assert len(items)==len(manifest['files'])==1088
 # Strictly bounded real-source data-address gate; no model invocation.
 for pin in [manifest['files'][0],manifest['files'][len(manifest['files'])//2],manifest['files'][-1]]:
  p=source/pin['relative_path'];a=np.load(p,mmap_mode='r',allow_pickle=False);b=np.memmap(p,dtype='<u2',mode='r',offset=items[pin['sample_id']]['data_offset'],shape=tuple(pin['shape']))
  for layer in [0,31,63]:
   for row in [0,pin['shape'][1]//2,pin['shape'][1]-1]:assert np.array_equal(a[layer,row],b[layer,row])
  a._mmap.close();b._mmap.close()
 LOCAL.mkdir(exist_ok=True);p=LOCAL/(h+'.json');q=p.with_suffix(f'.{os.getpid()}.pending');q.write_text(json.dumps(dict(manifest_sha256=h,host=os.environ['HOSTNAME'],files=items)));q.replace(p)
 receipt=dict(status='PASS',slot=slot,files=len(items),manifest_sha256=h,local_cache_sha256=digest(p),exact_header_and_full_size=True,verified_source_signatures=True,bounded_real_data_address_equal=True,seconds=time.time()-start,raw_source_changed=False,time=time.time());(ROOT/'control'/f'SOURCE_CACHE_READY_{slot}.json').write_text(json.dumps(receipt));print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 import sys
 build(int(sys.argv[1]))
