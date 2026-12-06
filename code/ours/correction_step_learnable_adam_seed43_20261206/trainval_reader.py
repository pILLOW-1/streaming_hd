"""Label-free physical container map restricted to current TRAIN/VAL trajectories."""
import json,hashlib
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def load(domain,part):
 assert domain in ['Logic','Factuality'] and part in ['train','val','test'] # legacy physical shard names, not current evaluation splits
 root=Path('/workspace/qwen_relation')/domain/part
 p=root/'TOKEN_WRITE_RECEIPT.json'
 if not p.exists():p=root/'TOKEN_FEATURE_MANIFEST.json'
 rb=p.read_bytes();receipt=json.loads(rb);ob=(root/'TOKEN_OFFSETS.json').read_bytes();offsets=json.loads(ob);lookup={r['sample_id']:r for r in offsets}
 index=Path('/workspace/qwen_relation/indexes/qwen_c18_frozen_history_20261114')/(domain+'.'+part+'.json');ib=index.read_bytes();idx=json.loads(ib);native={r['sample_id']:r for r in idx['rows']}
 assert len(lookup)==len(offsets)==len(native)==receipt['rows'] and set(lookup)==set(native)
 assert receipt['full_native_SHA256']==idx['full_sha'] and receipt['width']==5120 and receipt['dtype']=='bfloat16_bits'
 assert receipt['model_revision']==receipt['tokenizer_revision']=='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
 if 'offsets_SHA256'in receipt:assert sha(ob)==receipt['offsets_SHA256']
 plan=json.loads((HERE/'SPLIT.json').read_text());records=[r for r in plan['domains'][domain]['records']if r['old_split']==part];assert all(r['split']in ['train','val']for r in records)
 order={r['sample_id']:i for i,r in enumerate(idx['rows'])};records.sort(key=lambda r:order[r['sample_id']]);history=[];keys=[]
 for r in records:
  sample=r['sample_id'];row=native[sample];entry=lookup[sample];origin=row['origin'];ids=r['retained_original_step_ids'];assert ids==sorted(set(ids))
  assert entry['token_SHA256']==row['token_sha'] and entry['spans'][0][0]==origin
  if not ids:continue
  spans=row['step_token_spans'][:ids[-1]+1];assert all(origin<=a<b<=entry['spans'][0][1]for a,b in spans)
  assert all(a[1]<=b[0]for a,b in zip(spans,spans[1:]));start=len(keys);keys.extend(sample+':'+str(i)for i in ids);history.append((entry['offset'],origin,spans,None,slice(start,len(keys)),ids))
 pins=dict(receipt=sha(rb),offsets=sha(ob),history_index=sha(ib),positions=sha(json.dumps(keys).encode()),scope='current TRAIN/VAL only; legacy physical split names retained')
 return SimpleNamespace(root=root,receipt=receipt,history=history,keys=keys,pins=pins)
