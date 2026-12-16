import sys,json,hashlib
from pathlib import Path
root=Path(sys.argv[1])
r=root/'result'
doms=['Logic','Factuality','Science']
idx={}
data={}
for d in doms:
 f=r/(d+'.json')
 if not f.exists():continue
 records=json.loads(f.read_text());assert len(records)==5
 mix=[]
 for i,z in enumerate(records):
  assert z['domain']==d and z['arm']==i and z['n']=={'Factuality':16299,'Logic':39603,'Science':157302}[d]
  mix.append((z['pre']-z['prefix'])/(z['pre']-z['post']))
 assert max(mix)-min(mix)<1e-6
 data[d]=records
 idx[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
lines=['# Fixed-layer validation | Qwen3.8-27B','', 'Validation only. Every readout uses the same retained positions and selects its own joint validation epoch. Changes in Step scores can reflect the selected epoch. The event heads do not backpropagate through the Step probability.','']
for k,label in [('step','Step AUROC (%)'),('prefix','Prefix AUROC (%)'),('pre','Prefix A_pre (%)'),('post','Prefix A_post (%)'),('repair_adj','Correction AUROC (%)'),('reentry_adj','Re-entry AUROC (%)'),('epoch','Selected epoch')]:
 lines+=['## '+label,'','| Arm | Logic | Fact | Science |','|---|---:|---:|---:|']
 for i in range(5):
  vals=[]
  for d in doms:
   if d not in data:vals.append('');continue
   v=data[d][i][k]
   vals.append(str(v) if k=='epoch' else f'{v*100:.2f}')
  lines.append(f'| E{i} | '+' | '.join(vals)+' |')
 lines.append('')
lines+=['## Coverage','','| Domain | Retained TRAIN + VAL | VAL | Corrections / eligible | Re-entries / eligible |','|---|---:|---:|---:|---:|']
for d,rs in data.items():
 z=rs[0];lines.append(f"| {d} | {z['n']} | {z['nval']} | {z['repair_count']} / {z['U']} | {z['reentry_count']} / {z['R']} |")
lines+=['','Prefix A_pre and A_post compare all positives with negatives before and after any earlier positive Prefix, respectively. Correction and re-entry require a current negative Step and an adjacent retained original predecessor. For correction the preceding Prefix is positive. For re-entry it is negative with at least one earlier positive Prefix. The respective targets are a negative and a positive current Prefix. Metrics were recomputed from saved validation scores via average ranks.','','One seed. No TEST inference. Scores compare readouts at fixed layers and cannot establish a causal interpretation of the delimiter.']
(r/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(r/'index.json').write_text(json.dumps(idx,indent=2)+'\n')
f=root/'README.md'
s=f.read_text(encoding='utf-8-sig').split('Status:')[0]
s+=f'Status: {len(data)*5}/15 validation fits verified. [Results](result/RESULTS.md). No TEST.\n'
s+='\n## Reproduction\n\nThe [extractor](code/extract.py) reads the Qwen3.8-27B checkpoint at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 with Transformers 5.5.4, PyTorch 2.8.0 and BF16. A local ready marker signals verified model availability. The private data.gz contains records [domain, split, sample ID, original token IDs through final retained endpoint, steps]. Each ordered step is [original ID, inclusive start, exclusive end, Step label, Prefix label]. No answer or TEST data are used. Run extract.py then verify.py in a clean directory per domain. Extraction launches fit.py automatically.\n\nThe [branch implementation](code/branch.py) uses original absolute positions for native tokens. Each virtual newline has its own self-attention key and accesses earlier native keys. It cannot modify native convolution or recurrent history. An independent synthetic prefix check compares these states to separately evaluated prefixes by cosine similarity. This is a numerical check, not a guarantee of bitwise equivalence.\n'
f.write_text(s,encoding='utf-8')
