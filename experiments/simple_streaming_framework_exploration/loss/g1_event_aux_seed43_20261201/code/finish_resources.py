"""Return final admin evidence, prove no owned fits active, then terminate both pods."""
from pathlib import Path
import json,base64,hashlib,tarfile,io,time
import operate as o
returned=o.r.STATE/'returned';payload={}
for d in ['Logic','Factuality']:
 a=returned/'reports'/('INDEPENDENT_ACCEPTANCE.'+d+'.json');v=json.loads(a.read_text())[0]
 assert v['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED'and v['validated_candidates']==64
 for p in [a,o.r.STATE/('RETURN_RECEIPT.'+d+'.json')]:payload[p.name]=p.read_text()
code=f'''from pathlib import Path
import json,base64,hashlib,tarfile,io
root=Path({o.REMOTE!r});payload={payload!r}
assert all(len(list((root/d/'SimpleStreaming').glob('layer_*/DONE.json')))==64 and(root/d/'SimpleStreaming/TEST_COMPLETE.json').exists()for d in ['Logic','Factuality'])
for name,text in payload.items():(root/'reports'/name).write_text(text)
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz')as tar:
 for folder in ['control','reports','logs']:
  for p in(root/folder).rglob('*'):
   if p.is_file()and p.suffix not in ['.lock','.pending']:tar.add(p,arcname=p.relative_to(root).as_posix())
blob=buf.getvalue();print(json.dumps(dict(bytes=len(blob),SHA256=hashlib.sha256(blob).hexdigest(),data=base64.b64encode(blob).decode())))
'''
receipt=json.loads(o.r.python(0,code,45));blob=base64.b64decode(receipt.pop('data'));assert len(blob)==receipt['bytes']and hashlib.sha256(blob).hexdigest()==receipt['SHA256']
(o.r.STATE/'returned_final_admin.tar.gz').write_bytes(blob);o.r.save(o.r.STATE/'FINAL_ADMIN_RETURN.json',receipt)
proofcode=f'''from pathlib import Path
import json
root=Path({o.REMOTE!r});active=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=p.read_bytes().split(bytes([0]))
  if str(root/'code/worker.py').encode()in args:active.append(int(p.parent.name))
 except(FileNotFoundError,PermissionError,ProcessLookupError):pass
assert not active,active
print(json.dumps(dict(active_worker_PIDs=active,all_completed=all(len(list((root/d/'SimpleStreaming').glob('layer_*/DONE.json')))==64 and(root/d/'SimpleStreaming/TEST_COMPLETE.json').exists()for d in ['Logic','Factuality']))))
'''
proofs={}
for slot in range(2):
 if o.r.api.call(['pod','get',o.r.pod(slot)])['desiredStatus']=='EXITED':
  proofs[str(slot)]=json.loads((o.r.STATE/f'STOP_{slot}.json').read_text());assert proofs[str(slot)]['all_fits_complete'] and proofs[str(slot)]['active_worker_PIDs']==[]
 else:
  proofs[str(slot)]=json.loads(o.r.python(slot,proofcode,30));assert proofs[str(slot)]['all_completed']
o.r.save(o.r.STATE/'FINAL_TWO_CARD_IDLE_PROOF.json',proofs)
for slot in range(2):
 if o.r.api.call(['pod','get',o.r.pod(slot)])['desiredStatus']!='EXITED':o.r.api.call(['pod','stop',o.r.pod(slot)])
 assert o.r.api.call(['pod','get',o.r.pod(slot)])['desiredStatus']=='EXITED'
for slot in range(2):o.r.api.call(['pod','delete',o.r.pod(slot)])
pods=o.r.api.safe_pods(o.r.api.call(['pod','list']));volumes=o.r.api.call(['network-volume','list']);ids=[o.r.pod(i)for i in range(2)]
assert not any(p['id']in ids for p in pods)
assert any(v['id']=='fcsu28qkr3'and v['size']==1000 for v in volumes)
final=dict(status='ALL_OWNED_PODS_TERMINATED',pods=ids,actual_pod_list=pods,original_volume_verified=volumes,all_artifacts_returned_and_independently_accepted=True,time=time.time())
o.r.save(o.r.STATE/'TEARDOWN_VERIFIED.json',final);print(json.dumps(final))
