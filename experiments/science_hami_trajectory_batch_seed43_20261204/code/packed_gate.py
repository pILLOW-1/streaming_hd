"""Synthetic input-channel check, no scientific model replay."""
from pathlib import Path
import json,tempfile,hashlib,sys,copy
import numpy as np
import torch
import packed_prefetch as stage
from packed_reader import load
from science_inputs import ScienceInputs
from reader_host import Heads

with tempfile.TemporaryDirectory(prefix='science_pack_gate_') as tmp:
 root=Path(tmp);here=root/'source';here.mkdir();source=root/'raw';source.mkdir()
 rows=[];files=[];expected={};rng=np.random.default_rng(42)
 for part in ['train','val']:
  sid=part;bits=torch.from_numpy(rng.normal(size=(7,5120)).astype('float32')).bfloat16().view(torch.int16).numpy().view(np.uint16)
  raw=np.broadcast_to(bits,(64,7,5120)).copy();np.save(source/(sid+'.npy'),raw)
  spans=[[0,2],[3,4],[4,7]]
  rows.append(dict(sample_id=sid,split=part,origin=0,end=7,all_spans=spans,retained_original_step_ids=[0,2],native_input_SHA256='synthetic'))
  files.append(dict(sample_id=sid,relative_path=sid+'.npy',bytes=(source/(sid+'.npy')).stat().st_size,shape=list(raw.shape),native_input_SHA256='synthetic',native_span=[0,7]))
  visible=(bits.astype(np.uint32)<<16).view(np.float32);pooled=stage.pools(visible,spans,0,('prefix_exp',))['prefix_exp'];pooled[[0,2]]=stage.pools(visible,[spans[i] for i in [0,2]],0,('prefix_exp',))['prefix_exp']
  expected[part]=(np.concatenate([bits[a:b] for a,b in spans]),pooled)
 # Four disjoint rows per part exercise simultaneous CPU writers.
 import shutil
 originals=list(rows)
 for row in originals:
  original=next(f for f in files if f['sample_id']==row['sample_id'])
  for k in range(1,4):
   sid=row['sample_id']+str(k);newrow=dict(row,sample_id=sid);newfile=dict(original,sample_id=sid,relative_path=sid+'.npy')
   shutil.copy2(source/original['relative_path'],source/newfile['relative_path']);rows.append(newrow);files.append(newfile)
 for part in expected:
  b,p=expected[part];expected[part]=(np.concatenate([b]*4),np.concatenate([p]*4))
 (here/'SCIENCE_MANIFEST.json').write_text(json.dumps(dict(files=files)));(here/'SPLIT.json').write_text(json.dumps(dict(domains={'Science':dict(records=rows)})));(here/'COPY_CLOSEOUT.json').write_text(json.dumps(dict(destination=str(source))))
 stage.HERE=here;stage.CACHE=root/'packs';stage.CACHE.mkdir();stage.produce(1)
 # Redirect this gate only, never production files.
 import packed_reader
 original=packed_reader.Path
 def redirected(s):return stage.CACHE if s=='/opt/science_packed_cache' else original(s)
 packed_reader.Path=redirected
 for part in ['train','val']:
  class Data:pass
  d=Data();d.part=part;d.y=[0,1]*4
  x,proof=load(d,1,here,ScienceInputs,device='cpu');bits,prefix=expected[part]
  actual=x.gpu_bank if part=='train' else x.host_bank
  assert np.array_equal(actual.cpu().view(torch.int16).numpy().view(np.uint16),bits)
  assert np.array_equal(x.prefix.numpy(),prefix) and x.lookup==[i*3+j for i in range(4) for j in [0,2]] and x.bounds==[[i*6+a,i*6+b] for i in range(4) for a,b in [[0,2],[2,3],[3,6]]] and x.trajectories==[[i*3,3] for i in range(4)]
  assert len(x.histories([0,2])[0])==3
 print(json.dumps(dict(status='PASS',all_packed_bits=True,full_prefix_bitwise=True,gaps_and_lookup_preserved=True,CPU_channel_gate=True,GPU_placement_gate='UNCHANGED_PREVIOUSLY_VALIDATED_COPY',scientific_replay=False)))
