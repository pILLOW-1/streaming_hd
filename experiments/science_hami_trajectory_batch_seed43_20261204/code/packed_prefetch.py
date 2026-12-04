"""Finite CPU producer of verified disposable next-layer input packs."""
import os,sys,time,json,hashlib,shutil,concurrent.futures
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code/a2_original')
sys.path.insert(0,str(BASE));from pooling import pools
ROOT=Path('/workspace/qwen_relation/results/science_hami_trajectory_batch_seed43_20261204')
CACHE=Path('/opt/science_packed_cache');CACHE.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def produce(layer):
 mf=json.loads((HERE/'SCIENCE_MANIFEST.json').read_text());files={r['sample_id']:r for r in mf['files']}
 plan=json.loads((HERE/'SPLIT.json').read_text());records=plan['domains']['Science']['records']
 close=json.loads((HERE/'COPY_CLOSEOUT.json').read_text());directory=CACHE/f'layer_{layer:02d}';directory.mkdir(exist_ok=True)
 report=dict(layer=layer,manifest_SHA256=sha(HERE/'SCIENCE_MANIFEST.json'),plan_SHA256=sha(HERE/'SPLIT.json'),parts={},files={})
 (directory/'BUILDING.json').write_text(json.dumps(dict(PID=os.getpid(),time=time.time(),layer=layer)))
 for part in ['train','val']:
  rows=[r for r in records if r['split']==part]
  nt=sum(sum(b-a for a,b in r['all_spans'][:max(r['retained_original_step_ids'])+1]) for r in rows)
  ns=sum(max(r['retained_original_step_ids'])+1 for r in rows)
  bank=np.lib.format.open_memmap(directory/(part+'_bank.npy'),mode='w+',dtype='<u2',shape=(nt,5120))
  prefix=np.lib.format.open_memmap(directory/(part+'_prefix.npy'),mode='w+',dtype='<f4',shape=(ns,5120))
  meta=dict(lookup=[],bounds=[],trajectories=[]);offset=0;cursor=0
  jobs=[]
  for row in rows:
   n=max(row['retained_original_step_ids'])+1;spans=row['all_spans'][:n];begin=offset;first=cursor
   meta['lookup'].extend(cursor+int(i) for i in row['retained_original_step_ids']);meta['trajectories'].append([cursor,n])
   for a,b in spans:meta['bounds'].append([offset,offset+b-a]);offset+=b-a
   jobs.append((row,begin,offset,first,n));cursor+=n
  def write_row(job):
   row,begin,end,first,n=job;pin=files[row['sample_id']];path=Path(close['destination'])/pin['relative_path'];st=path.stat()
   assert st.st_size==pin['bytes'] and row['native_input_SHA256']==pin['native_input_SHA256'] and pin['native_span']==[row['origin'],row['end']]
   raw=np.load(path,mmap_mode='r',allow_pickle=False);assert list(raw.shape)==pin['shape'] and raw.dtype==np.dtype('<u2');tokens=raw[layer-1]
   spans=row['all_spans'][:n];origin=row['origin'];pieces=[]
   for a,b in spans:
    lo,hi=a-origin,b-origin;assert 0<=lo<hi<=len(tokens);pieces.append(tokens[lo:hi])
   packed=np.concatenate(pieces);assert len(packed)==end-begin;bank[begin:end]=packed;assert np.array_equal(bank[begin:end],packed)
   del pieces,packed
   visible=(np.asarray(tokens[:spans[-1][1]-origin],dtype=np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all()
   pooled=pools(visible,spans,origin,('prefix_exp',))['prefix_exp'];ids=row['retained_original_step_ids']
   if len(ids)!=n:pooled[ids]=pools(visible,[spans[i] for i in ids],origin,('prefix_exp',))['prefix_exp']
   prefix[first:first+n]=pooled;assert np.array_equal(prefix[first:first+n],pooled)
   raw._mmap.close()
  with concurrent.futures.ThreadPoolExecutor(4) as executor:
   for _ in executor.map(write_row,jobs):pass
  assert offset==nt and cursor==ns
  bank.flush();prefix.flush();del bank,prefix
  (directory/(part+'_meta.json')).write_text(json.dumps(meta));report['parts'][part]=dict(tokens=nt,original_steps=ns,retained=len(meta['lookup']))
 for p in directory.iterdir():
  if p.name in ['READY.json','READY.pending']:continue
  st=p.stat();report['files'][p.name]=dict(SHA256=sha(p),signature=[st.st_size,st.st_mtime_ns,st.st_ino])
 report.update(status='VERIFIED_PACKED_NEXT_LAYER',source_values_compared_after_write=True,pooling_SHA256=sha(BASE/'pooling.py'),time=time.time())
 (directory/'READY.pending').write_text(json.dumps(report));(directory/'READY.pending').replace(directory/'READY.json')
 print('PACK_READY',layer,flush=True)

if __name__=='__main__':
 slot=int(sys.argv[1]);deadline=float(sys.argv[2]);live=ROOT/'control'/f'LIVE_{slot}.json'
 while time.time()<deadline:
  for d in CACHE.glob('layer_*'):
   layer=int(d.name.split('_')[1])
   if (ROOT/'Science/HaMIStepPreviousStateTrajectoryBatch'/f'layer_{layer:02d}/DONE.json').exists():
    assert d.resolve().parent==CACHE.resolve() and not d.is_symlink();shutil.rmtree(d)
  if not live.exists():time.sleep(2);continue
  v=json.loads(live.read_text());layer=v.get('pending_cache_layer')
  for active in v.get('active',[]):
   d=CACHE/f"layer_{active['layer']:02d}"
   if (d/'BUILDING.json').exists() and not (d/'READY.json').exists():layer=active['layer'];break
  if v.get('completed')==64:break
  if layer is None or (CACHE/f'layer_{layer:02d}/READY.json').exists():time.sleep(2);continue
  if shutil.disk_usage(CACHE).free<40*2**30:time.sleep(2);continue
  produce(layer)
