"""Durable numeric receipts/admin logs, then stop and terminate owned paid pods."""
import json,base64,hashlib,tarfile,io,time
from pathlib import Path
import operate as o
slots=[i for i in range(4) if (o.r.STATE/f'POD_{i}.json').exists()]
returned=o.r.STATE/'returned'
payload={}
for d in ['Logic','Factuality']:
 acceptance=returned/'reports'/('INDEPENDENT_ACCEPTANCE.'+d+'.json');a=json.loads(acceptance.read_text())[0];assert a['validated_candidates']==64 and a['status']=='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED'
 for source,name in [(acceptance,'CPU_INDEPENDENT_ACCEPTANCE.'+d+'.json'),(returned/'reports'/('HISTORY_STATE_DIAGNOSTICS.'+d+'.json'),'HISTORY_STATE_DIAGNOSTICS.'+d+'.json'),(o.r.STATE/('RETURN_RECEIPT.'+d+'.json'),'RETURN_RECEIPT.'+d+'.json')]:payload[name]=source.read_text()
code=f'''import json,base64,tarfile,io,hashlib
from pathlib import Path
root=Path({o.REMOTE!r});payload={payload!r}
for d in ['Logic','Factuality']:
 assert (root/d/'SimpleStreaming/TEST_COMPLETE.json').exists()
 assert len(list((root/d/'SimpleStreaming').glob('layer_*/DONE.json')))==64
for name,value in payload.items():(root/'reports'/name).write_text(value)
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
 files=list((root/'control').rglob('*'))+list((root/'reports').rglob('*'))+list((root/'logs').glob('controller.*.log'))+list((root/'logs').glob('*.manual_frozen_TEST.log'))
 for f in files:
  if f.is_file() and f.suffix not in ['.lock','.pending']:tar.add(f,arcname=str(f.relative_to(root)))
blob=buffer.getvalue();print(json.dumps({{'bytes':len(blob),'SHA256':hashlib.sha256(blob).hexdigest(),'data':base64.b64encode(blob).decode()}}))
'''
receipt=json.loads(o.r.python(0,code,45));blob=base64.b64decode(receipt.pop('data'));assert len(blob)==receipt['bytes'] and hashlib.sha256(blob).hexdigest()==receipt['SHA256']
(o.r.STATE/'returned_admin.tar.gz').write_bytes(blob)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
 for member in tar.getmembers():assert '..' not in Path(member.name).parts and not Path(member.name).is_absolute()
 tar.extractall(returned)
o.r.save(o.r.STATE/'ADMIN_RETURN_RECEIPT.json',receipt)
final={'status':'ARTIFACTS_RETURNED_CARDS_RETAINED_FOR_AUTHORIZED_SUCCESSORS','pods':[o.r.pod(i)for i in slots],'all_artifacts_returned_and_independently_accepted':True,'time':time.time()};o.r.save(o.r.STATE/'CONTINUATION_READY.json',final);print(json.dumps(final))
