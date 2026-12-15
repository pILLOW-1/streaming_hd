import hashlib,json
from pathlib import Path
def rd(p):return json.loads(Path(p).read_text())
r=rd('runtime/Science.json');audit=rd('runtime/age_audit.json')
assert r['identity']==rd('../transition_shaping_science_seed43_20261215/runtime/Science.json')['identity']
assert r['train']==117857 and r['val']==39445
for f,h in rd('runtime/control/STAGED.json').items():assert hashlib.sha256(Path('code',f).read_bytes()).hexdigest()==h
del r['identity']
assert r['counts']==[d['counts'] for d in audit]
for i,a in enumerate(audit):
 assert abs(r['controls']['negative_age']['val'][i]-a['negative_age'])<.00001
assert list(r['results'])==['E0','E1','E2','E3','E4','E5']
assert len(set(x['sha'] for x in r['results'].values()))==6
for x in [*r['results'].values(),*r['controls'].values()]:
 assert x['pairs']==[a['pairs'] for a in audit] and all(0<=v<=100 for v in x['val']+x['age_matched'])
assert r['results']['E4']['age_matched']==[50.,50.]
r.update(status='ORACLE_TRAIN_VAL_ONLY',split=43,training_seed=42,counts_order=['all','age=1','age>1'],events=['correction','re-entry'])
d=Path('result');d.mkdir(exist_ok=True)
(d/'index.json').write_text(json.dumps(r,indent=2)+'\n')
lines=['# Oracle diagnosis on Qwen Science, layer 47','','TRAIN and VAL only. Earlier gold Prefix labels locate the most recent change of state. These event AUROCs (%) require privileged history. No Step or Prefix detector is evaluated here.','']
for j,k in enumerate(r['events']):
 lines+=['## '+k.capitalize(),'','| Arm | Epoch | Science TRAIN | Science VAL | Science VAL, same age |','|---|---:|---:|---:|---:|']
 for name,x in (r['results']|r['controls']).items():
  train=format(x['train'][j],'.3f') if 'train'in x else ''
  lines.append('| {} | {} | {} | {:.3f} | {:.3f} |'.format(name,x.get('epoch',''),train,x['val'][j],x['age_matched'][j]))
 lines+=['','| Age | Events | Eligible steps | Rate |','|---|---:|---:|---:|']
 for n,(count,hit) in zip(['All','1','2 or more'],r['counts'][j]):
  lines.append(f'| {n} | {hit} | {count} | {100*hit/count:.2f}% |')
 lines+=['']
lines+=['Ages count retained steps since the last Prefix change strictly before the scored step. Age 1 is the first step after the transition. Only Step 0 positions with an unresolved or recovered prior state enter their corresponding risk sets. Same-age AUROC pools positive-negative pairs with exactly equal ages, weighting each pair equally. A time-only score ties by construction. The cosine control scores higher similarity as more likely to switch. Negative age scores earlier positions higher.','', 'E0 reuses pinned scores from the transition shaping diagnostic. The remaining arms use separate fits. Independent rank counts check saved scores and a second label-only calculation checks time controls and pair counts. A state onset can differ from the origin of a particular semantic error.']
(d/'README.md').write_text('\n'.join(lines)+'\n')
p=Path('README.md');p.write_text(p.read_text().replace('| Prepared |','| [VAL diagnostic complete](result/README.md). No TEST |'))
print('\n'.join(lines[:-3]))
