import json
from pathlib import Path
exp=Path(__file__).resolve().parents[1]
ds=['Logic','Factuality','Science']
arms=['E0','E1','E2','E3','E4']
data={}
for d,n in zip(ds,[10647,4167,39445]):
 path=exp/'runtime'/f'{d}.json'
 if not path.exists():continue
 a=json.loads(path.read_text())['results']
 assert list(a)==arms and all(row['n']==n and row['arm']==k and row['domain']==d for k,row in a.items())
 assert len(set((r['nU'],r['nR']) for r in a.values()))==1
 for k,r in a.items():
  assert abs(r['rho']-100*r['val_correction_rho']['AUROC'])<1e-6
  assert abs(r['prefix']-100*r['metrics']['prefix_AUROC'])<1e-6
  assert abs(r['step']-100*r['metrics']['step_AUROC'])<1e-6
  r['val_correction_rho']['eligibility']='preceding retained Prefix=1, current Step=0'
  assert r['pre']>=r['prefix']>=r['post']
 data[d]=a
 for k,r in a.items():print(d,k,r['epoch'],*[round(r[z],3) for z in ['step','prefix','pre','post','rho','eta']],r['duration'])
s='# Oracle duration, Qwen VAL\n\nPrivileged history only. AUROC in percent. E0 is a matched refit. Prefix pre and post share all positives and partition negatives by earlier positive Prefix history. Correction and re-entry use the preceding retained state U and R respectively, with current Step zero.\n'
for key,title in zip(['step','prefix','pre','post','rho','eta'],['Step','Prefix','Prefix A_pre','Prefix A_post','Correction','Re-entry']):
 s+='\n## '+title+'\n\n| Arm | Logic | Fact | Science |\n|---|---:|---:|---:|\n'
 for k in arms:s+='| '+k+' | '+' | '.join(format(data[d][k][key],'.2f') if d in data else '' for d in ds)+' |\n'
s+='\n## Selected epochs\n\n| Arm | Logic | Fact | Science |\n|---|---:|---:|---:|\n'
for k in arms:s+='| '+k+' | '+' | '.join(str(data[d][k]['epoch']) if d in data else '' for d in ds)+' |\n'
s+='\nEach arm selects its own epoch. E4 changes both the covariates and potentially the selected epoch. Nonzero age also reveals the prior state. E1 controls for that signal with binary indicators. These are diagnostic comparisons on the selection split, not deployable results.\n'
out=exp/'result'
(out/'README.md').write_text(s)
(out/'index.json').write_text(json.dumps(data,indent=2,allow_nan=False))
if len(data)==3:
 p=exp/'README.md';p.write_text(p.read_text().replace('| Pending |','| [VAL diagnostics complete](result/README.md). No TEST. |'))