"""Finite numerical-only return; exact byte/hash verification and immediate teardown."""
import json,time,base64,hashlib,tarfile,io
from pathlib import Path
import control as c
while time.time()<json.loads((c.STATE/'BUDGET.json').read_text())['deadline']-40:
 if (c.STATE/'CLOSED_0.json').exists():break
 try:
  code="import json,time;from pathlib import Path;r=Path("+repr(c.RUN)+");print(json.dumps(dict(time=time.time(),live=json.loads((r/'control/LIVE.json').read_text())if(r/'control/LIVE.json').exists()else None,accepted=(r/'reports/INDEPENDENT_ACCEPTANCE.json').exists(),errors=[json.loads(p.read_text())for p in(r/'control').glob('EXIT_*.json')if json.loads(p.read_text())['returncode']!=0])))"
  status=json.loads(c.command(0,code));c.write(c.STATE/'FINISH_STATUS.json',status)
  if status['accepted']:
   manifest=json.loads(c.command(0,"from pathlib import Path;print(Path("+repr(c.RUN+'/reports/RETURN_MANIFEST.json')+").read_text())"));assert manifest['numeric_only'];payload=bytearray()
   for first in range(0,manifest['bytes'],24000):
    code="import base64;from pathlib import Path;p=Path("+repr(manifest['path'])+");f=p.open('rb');f.seek("+str(first)+");print(base64.b64encode(f.read(24000)).decode())"
    payload.extend(base64.b64decode(c.command(0,code).strip()))
   assert len(payload)==manifest['bytes'] and hashlib.sha256(payload).hexdigest()==manifest['SHA256']
   dest=c.STATE.parent/'result';(c.STATE/'NUMERIC_CURVES.tar.gz').write_bytes(payload)
   with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz')as tar:
    for member in tar.getmembers():
     assert member.isfile()and not member.name.startswith('/')and '..'not in Path(member.name).parts
     assert member.name.endswith(('/CURVE.json','/BATCH_CURVE.json'))or member.name=='reports/INDEPENDENT_ACCEPTANCE.json'
     out=dest/member.name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(tar.extractfile(member).read())
   report=json.loads((dest/'reports/INDEPENDENT_ACCEPTANCE.json').read_text());assert report['status']=='INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED'and report['TEST_evaluations']==0
   c.write(c.STATE/'RETURNED_AND_VERIFIED.json',dict(time=time.time(),bytes=len(payload),SHA256=manifest['SHA256'],tasks=9,TEST_evaluations=0))
   c.command(0,"from pathlib import Path;Path("+repr(c.RUN+'/reports/ALL_ACCEPTED_AND_RETURNED.json')+").write_text('{}')")
   c.close(0);break
 except Exception as e:c.write(c.STATE/'FINISH_DRIVER_ERROR.json',dict(time=time.time(),error=str(e)[-1600:]))
 time.sleep(12)
c.write(c.STATE/'FINITE_DRIVER_EXIT.json',dict(time=time.time(),returned=(c.STATE/'RETURNED_AND_VERIFIED.json').exists()))
