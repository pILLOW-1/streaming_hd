"""Bounded explicit contiguous BF16 file reads; identical FP32 conversion."""
from pathlib import Path
import numpy as np,json,time,sys,os
def read_visible(path,offset,shape,layer,length):
 assert 1<=layer<=shape[0]and 0<length<=shape[1]and shape[2]==5120
 bits=np.empty((length,5120),dtype=np.uint32)
 with Path(path).open('rb',buffering=0)as f:
  f.seek(offset+(layer-1)*shape[1]*5120*2)
  for start in range(0,length,1024):
   end=min(start+1024,length);size=(end-start)*5120*2;data=f.read(size);assert len(data)==size,'Truncated BF16 input'
   bits[start:end]=np.frombuffer(data,dtype='<u2').reshape(end-start,5120)
 np.left_shift(bits,16,out=bits)
 return bits.view(np.float32)
def gate(slot):
 import source_cache as c
 start=time.time();manifest=json.loads((c.BASE/'SCIENCE_MANIFEST.json').read_text());cache=c.get_cache(c.digest(c.BASE/'SCIENCE_MANIFEST.json'));close=json.loads((c.BASE/'COPY_CLOSEOUT.json').read_text());source=Path(close['destination']);checked=0
 for pin in [manifest['files'][0],manifest['files'][len(manifest['files'])//2],manifest['files'][-1]]:
  p=source/pin['relative_path'];raw=np.load(p,mmap_mode='r',allow_pickle=False);n=min(128,pin['shape'][1])
  for layer in [1,32,64]:
   expected=(np.array(raw[layer-1,:n],dtype=np.uint32)<<16).view(np.float32);actual=read_visible(p,cache[pin['sample_id']]['data_offset'],pin['shape'],layer,n);assert np.array_equal(expected,actual);checked+=actual.size
  raw._mmap.close()
 receipt=dict(status='PASS',slot=slot,real_source_elements=checked,bitwise_FP32_equal=True,bounded_read_bytes=1024*5120*2,source_unchanged=True,model_calls=0,seconds=time.time()-start,time=time.time());(c.ROOT/'control'/f'DIRECT_IO_GATE_{slot}.json').write_text(json.dumps(receipt));print(json.dumps(receipt),flush=True)
if __name__=='__main__':gate(int(sys.argv[1]))
