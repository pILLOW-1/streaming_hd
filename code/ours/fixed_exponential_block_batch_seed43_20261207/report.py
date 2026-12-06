"""Render only independently accepted domain/arm cells; unfinished cells stay empty."""
from pathlib import Path
import json
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments/simple_streaming_framework_exploration/readout'/S.name;R=E/'result'
domains=['Math','Science','Logic','Multi-hop','Factuality'];arms=['FixedExponentialBlocks256','FixedExponentialBlocks512']
cells={p.stem:json.loads(p.read_text())for p in R.glob('*.json')if any(p.stem.endswith('.'+a)for a in arms)}
for v in cells.values():assert v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED'
reference=json.loads((R/'REFERENCE.json').read_text());text='# Fixed exponential: fixed-size mixed trajectory blocks\n\nOriginal representations, heads, initialization, three-state CE and selection are preserved. Each epoch permutes trajectories, concatenates their chronological supervised positions and slices exact256/512 batches, with a shorter final batch. The Prefix representation retains the original full causal history. No normalization is introduced.\n'
for level in ['step','prefix']:
 text+='\n## '+level.title()+' TEST AUROC (%)\n\n| Configuration | Math | Science | Logic | Multi-hop | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 for arm,name in [('reference','Fixed exponential (trajectory batch)'),(arms[0],'Fixed exponential (mixed blocks256)'),(arms[1],'Fixed exponential (mixed blocks512)')]:
  values=[]
  for d in domains:
   v=reference.get(d)if arm=='reference'else cells.get(d+'.'+arm)
   values.append(''if v is None else f"{v['metrics'][level]['AUROC']*100:.2f}")
  text+='| '+name+' | '+' | '.join(values)+' |\n'
text+='\n## Selected models and decomposition\n\n| Domain | Batch | Layer | Epoch | Step A_pre | Step A_post | Prefix A_pre | Prefix A_post |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
for key,v in sorted(cells.items()):
 vals=[v['decomposition'][l][k]*100 for l in ['step','prefix']for k in ['A_pre','A_post']]
 text+='| '+v['domain']+' | '+v['configuration'].removeprefix('FixedExponentialBlocks')+' | '+str(v['selection']['layer'])+' | '+str(v['selection']['epoch'])+' | '+' | '.join(f'{x:.2f}'for x in vals)+' |\n'
text+='\n## Protocol\n\nEach domain/arm independently searches64 layers with Adam lr.001,weight decay.0001,seed42,max100epochs,patience10. Joint VAL mean Step/Prefix AUROC then mean AP then lower marginal BCE chooses the frozen selected model. TEST runs once per arm/domain; independent saved-only checks recompute all64 selected VAL predictions, global selection, TEST metrics/IDs/labels/coverage, checkpoint and prediction hashes. Additional independent model replay is WAIVED by direct human instruction.\n\nBatch size and optimizer updates per epoch change together. This is a one-seed descriptive comparison and does not isolate a causal mechanism. Original feature banks remain; no volume expansion or source deletion. Up to4 cards,aggregate<=3.56USD/hour,hard1hour including setup,immediate deletion on completion or at the deadline.\n'
(R/'RESULTS.md').write_text(text,encoding='utf-8');status='COMPLETE_INDEPENDENTLY_ACCEPTED'if len(cells)==6 else'PARTIAL_INDEPENDENTLY_ACCEPTED'
(R/'index.json').write_text(json.dumps(dict(status=status,completed=sorted(cells),expected_cells=6,results='RESULTS.md'),indent=2)+'\n')
for p in [S/'config.json',E/'config.json']:
 v=json.loads(p.read_text());v['status']=status;v['completed']=sorted(cells);p.write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps(dict(status=status,completed=sorted(cells))))

p=E/'README.md';lines=p.read_text(encoding='utf-8').splitlines()
for i,line in enumerate(lines):
 for b in [256,512]:
  if line.startswith('| Fixed exponential blocks'+str(b)+' |'):
   fields=[x.strip()for x in line.strip('|').split('|')];fields[-1]=str(sum((d+'.FixedExponentialBlocks'+str(b))in cells for d in ['Logic','Factuality','Science']))+'/3 domains independently accepted';lines[i]='| '+' | '.join(fields)+' |'
p.write_text('\n'.join(lines).split('\n## Verified results')[0]+'\n\n## Verified results\n\n[Results](result/RESULTS.md). Status: '+status+'.\n',encoding='utf-8')
