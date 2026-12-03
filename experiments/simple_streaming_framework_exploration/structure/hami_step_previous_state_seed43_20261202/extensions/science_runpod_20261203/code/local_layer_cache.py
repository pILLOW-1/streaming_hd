"""Verified, disposable layer slices on container disk; NAS originals untouched."""
import sys,json,time,hashlib,os,shutil
from pathlib import Path
import numpy as np
source=Path(sys.argv[1]);layer=int(sys.argv[2]);root=Path('/opt/science_layer_cache')
root.mkdir(exist_ok=True);target=root/f'layer_{layer:02d}';target.mkdir(exist_ok=True)
mf=json.loads((source/'SCIENCE_MANIFEST.json').read_text());close=json.loads((source/'COPY_CLOSEOUT.json').read_text());origin=Path(close['destination'])
needed=sum(r['shape'][1]*r['shape'][2]*2+256 for r in mf['files']);reserve=20*2**30
assert shutil.disk_usage(root).free>needed+reserve,(needed,shutil.disk_usage(root).free)
proof=[];start=time.time()
for row in mf['files']:
 p=origin/row['relative_path'];st=p.stat();assert st.st_size==row['bytes']
 raw=np.load(p,mmap_mode='r',allow_pickle=False);part=np.asarray(raw[layer-1]);digest=hashlib.sha256(part.tobytes()).hexdigest()
 out=target/(row['sample_id']+'.npy');tmp=out.with_suffix('.pending')
 with tmp.open('wb') as f:np.save(f,part,allow_pickle=False)
 os.replace(tmp,out);check=np.load(out,mmap_mode='r',allow_pickle=False)
 assert check.dtype==part.dtype and check.shape==part.shape and hashlib.sha256(check.tobytes()).hexdigest()==digest
 z=out.stat();proof.append(dict(sample_id=row['sample_id'],cache=str(out),signature=[z.st_size,z.st_mtime_ns,z.st_ino],source_signature=[st.st_size,st.st_mtime_ns,st.st_ino],source_SHA256=row['SHA256'],slice_SHA256=digest))
 raw._mmap.close();check._mmap.close()
 (target/'PROGRESS.json').write_text(json.dumps(dict(files=len(proof),total=len(mf['files']),elapsed=time.time()-start)))
ready=dict(status='VERIFIED_LAYER_SLICE_CACHE',layer=layer,manifest_SHA256=hashlib.sha256((source/'SCIENCE_MANIFEST.json').read_bytes()).hexdigest(),rows=proof,elapsed=time.time()-start,originals_preserved=True)
tmp=target/'READY.pending';tmp.write_text(json.dumps(ready));tmp.replace(target/'READY.json')
print(json.dumps(dict(layer=layer,files=len(proof),bytes=needed,elapsed=ready['elapsed'])),flush=True)
