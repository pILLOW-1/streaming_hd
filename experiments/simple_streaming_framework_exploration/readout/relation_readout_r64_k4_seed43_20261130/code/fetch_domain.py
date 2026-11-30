"""Return a completed domain only; retain every fit/checkpoint, no model replay."""
import sys,json,hashlib,tarfile,subprocess
from pathlib import Path
import operate as o
domain=sys.argv[1];assert domain in ['Logic','Factuality']
code=f'''import tarfile,hashlib,json
from pathlib import Path
root=Path({o.REMOTE!r});domain={domain!r}
assert (root/domain/'SimpleStreaming/TEST_COMPLETE.json').exists()
assert len(list((root/domain/'SimpleStreaming').glob('layer_*/DONE.json')))==64
archive=root/('returned_'+domain+'.tar.gz')
files=list((root/'code').rglob('*'))+list((root/domain).rglob('*'))+list((root/'reports').rglob('*'))+list((root/'logs').glob(domain+'.*.log'))
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
 for f in files:
  if f.is_file() and f.suffix not in ['.lock','.pending'] and '__pycache__' not in f.parts:tar.add(f,arcname=str(f.relative_to(root)))
h=hashlib.sha256()
with archive.open('rb') as f:
 for block in iter(lambda:f.read(8<<20),b''):h.update(block)
print(json.dumps(dict(domain=domain,path=str(archive),bytes=archive.stat().st_size,SHA256=h.hexdigest())))
'''
receipt=json.loads(o.r.python(0,code,300));archive=o.r.STATE/('returned_'+domain+'.tar.gz')
with archive.open('wb') as out:
 proc=subprocess.run(o.r.command(0,'cat '+receipt['path']),stdout=out,stderr=subprocess.PIPE,timeout=300)
assert proc.returncode==0,proc.stderr.decode(errors='replace')[-500:]
assert archive.stat().st_size==receipt['bytes']
h=hashlib.sha256()
with archive.open('rb') as f:
 for block in iter(lambda:f.read(8<<20),b''):h.update(block)
assert h.hexdigest()==receipt['SHA256']
returned=o.r.STATE/'returned';returned.mkdir(exist_ok=True)
with tarfile.open(archive,'r:gz') as tar:
 for f in tar.getmembers():assert '..' not in Path(f.name).parts and not Path(f.name).is_absolute()
 tar.extractall(returned)
(o.r.STATE/('RETURN_RECEIPT.'+domain+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
