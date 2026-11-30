#!/usr/bin/env python3
"""SHA-verified retained RAW rows, source CPU only; stream without disk copies."""
from pathlib import Path
import hashlib,json,os,socket,sys
import numpy as np
W=Path(__file__).resolve().parent;C=json.loads((W/'CONFIG.json').read_text());domain,layer,role=sys.argv[1:4];rec=C['source'][domain];assert os.environ.get('PBS_JOBID')and not os.environ.get('CUDA_VISIBLE_DEVICES')and socket.gethostname().split('.')[0]==rec['host']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
assert sha(rec['manifest'])==rec['manifest_SHA256']and sha(C['split'])==C['split_SHA256'];m=json.loads(Path(rec['manifest']).read_text());e=m['layers'][layer];root=Path(e['root']);p=root/'position_id.npy';assert sha(p)==e['files']['position_id.npy']['SHA256'];keys=np.load(p,allow_pickle=False);assert len(keys)==len(set(keys.tolist()));lookup={str(k):i for i,k in enumerate(keys)};plan=json.loads(Path(C['split']).read_text())['domains'][domain]['records'];wanted=[r['sample_id']+':'+str(i)for part in(['train','val']if role=='trainval'else['test'])for r in plan if r['split']==part for i in r['retained_original_step_ids']];idx=np.asarray([lookup[k]for k in wanted]);header=dict(domain=domain,layer=int(layer),role=role,n=len(wanted),width=5120,position_digest=hashlib.sha256(json.dumps(wanted).encode()).hexdigest(),source_manifest_SHA256=rec['manifest_SHA256'],files={name:e['files'][name]['SHA256']for name in ['local.npy','global.npy']});sys.stdout.buffer.write(json.dumps(header).encode()+b'\n');sys.stdout.buffer.flush()
for name in ['local.npy','global.npy']:
 p=root/name;assert sha(p)==e['files'][name]['SHA256'];a=np.load(p,mmap_mode='r',allow_pickle=False);assert a.dtype==np.float32 and a.shape==(m['positions'],5120)
 for start in range(0,len(idx),256):
  value=np.asarray(a[idx[start:start+256]],dtype=np.float32);assert np.isfinite(value).all();sys.stdout.buffer.write(value.tobytes(order='C'))
 sys.stdout.buffer.flush();a._mmap.close()
