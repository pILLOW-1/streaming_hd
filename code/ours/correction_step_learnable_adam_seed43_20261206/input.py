"""Exact eligible current-Step BF16 packing; source files retained and signature-pinned."""
from pathlib import Path
import sys,json,hashlib,importlib.util,numpy as np
HERE=Path(__file__).resolve().parent
PARENT=Path('/workspace/streaming_hd/ours/correction_readout_raw_probe_seed43_20261206')
spec=importlib.util.spec_from_file_location('raw_reader',PARENT/'worker.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw);raw.HERE=HERE;raw.m.HERE=HERE
from trainval_reader import load
raw.m.old_data=load
rd=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack(domain,layer,root):
 root.mkdir(parents=True,exist_ok=True);index=root/'INDEX.json'
 if index.exists():return rd(index)
 ev={p:raw.events(domain,p)for p in ['train','val']};wanted={}
 for part,rows in ev.items():
  for s,i,y in rows:assert i not in wanted.setdefault(s,{});wanted[s][i]=(part,y)
 meta={p:dict(keys=[],y=[],offsets=[0])for p in ev};files={p:(root/(p+'.bf16.bin')).open('wb',buffering=8*2**20)for p in ev};dig={p:hashlib.sha256()for p in ev};proof=[]
 def one(sample,getter,spans):
  for i,(part,y)in sorted(wanted[sample].items()):
   a,b=spans[i];bits=np.ascontiguousarray(getter(a,b),dtype='<u2');assert bits.shape==(b-a,5120)
   block=memoryview(bits).cast('B');files[part].write(block);dig[part].update(block);row=meta[part];row['keys'].append(sample+':'+str(i));row['y'].append(y);row['offsets'].append(row['offsets'][-1]+b-a)
 if domain!='Science':
  for part in ['train','val','test']: # Physical legacy containers, not current splits.
   old=load(domain,part);p=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy'];before=p.stat();assert before.st_size==pin['bytes'] and pin['layer']==layer
   bank=np.load(p,mmap_mode='r',allow_pickle=False);assert bank.dtype==np.dtype('<u2') and bank.shape==(old.receipt['tokens'],5120)
   for offset,origin,spans,history,slots,retained in old.history:
    sample=str(old.keys[slots.start]).rsplit(':',1)[0]
    if sample in wanted:one(sample,lambda a,b:bank[offset+a-origin:offset+b-origin],spans)
   bank._mmap.close();after=p.stat();assert(before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino);proof.append(dict(legacy_container=part,pins=old.pins,bytes=before.st_size))
 else:
  sourcecfg=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203');mf=rd(sourcecfg/'SCIENCE_MANIFEST.json');close=rd(sourcecfg/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED';pins={r['sample_id']:r for r in mf['files']};source=Path(close['destination']);verified=Path('/workspace/.science_copy_control_20261203/verified')
  for row in rd(HERE/'SPLIT.json')['domains'][domain]['records']:
   sample=row['sample_id']
   if sample not in wanted:continue
   pin=pins[sample];p=source/pin['relative_path'];before=p.stat();v=rd(verified/(sample+'.json'));assert v['status']=='verified' and v['SHA256']==pin['SHA256'] and[before.st_size,before.st_mtime_ns,before.st_ino]==v['signature'][:3];assert row['native_input_SHA256']==pin['native_input_SHA256']
   bank=np.load(p,mmap_mode='r',allow_pickle=False);assert list(bank.shape)==pin['shape'] and bank.dtype==np.dtype('<u2');origin=row['origin'];one(sample,lambda a,b:bank[layer-1,a-origin:b-origin],row['all_spans']);bank._mmap.close();after=p.stat();assert(before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino)
  proof=[dict(manifest_SHA256=sha(sourcecfg/'SCIENCE_MANIFEST.json'),acceptance_SHA256=sha(sourcecfg/'COPY_ACCEPTANCE.json'),originals_retained=True)]
 for part in ev:
  files[part].flush();files[part].close();row=meta[part];assert len(row['keys'])==len(set(row['keys']))==len(ev[part]);expected={s+':'+str(i):y for s,i,y in ev[part]};assert dict(zip(row['keys'],row['y']))==expected
  row.update(tokens=row['offsets'][-1],bytes=(root/(part+'.bf16.bin')).stat().st_size,SHA256=dig[part].hexdigest());assert row['bytes']==row['tokens']*5120*2
 report=dict(domain=domain,layer=layer,parts=meta,split_SHA256=sha(HERE/'SPLIT.json'),source_pins=proof,TEST=False,only_eligible_current_Step_tokens=True)
 index.write_text(json.dumps(report));return report
