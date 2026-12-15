import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=json.loads((root/'runtime/Science.json').read_text())
a=d['results']
assert sorted(a)==['E0','E1','E2','E3','E4']
for arm,r in a.items():
 assert r['trained_epochs']==100 and r['layer']==47 and r['n']==39445 and r['arm']==arm
 assert [v['epoch'] for v in r['fixed']]==[3,25,50,100]
 assert abs(r['prefix']-100*r['metrics']['prefix_AUROC'])<1e-5
 assert abs(r['rho']-100*r['val_correction_rho']['AUROC'])<1e-5
 assert all((z['n'],z['nU'],z['nR'])==(39445,19049,12054) for z in [r]+r['fixed'])
out=root/'result'
s='# Qwen Science L47, validation AUROC (%)\n\nE0 and E3 are online. E1, E2 and E4 use earlier gold labels. Prefix pre and post partition negatives by any earlier positive Prefix, retaining all positives. Event AUROC uses current Step zero and the respective previous retained state. Selection and reporting share VAL. No TEST.\n'
for j,name in enumerate(['3','25','50','100','individually selected']):
 s+=f'\n## Epoch {name}\n\n| Arm | Epoch | Step | Prefix | Pre | Post | Correction | Re-entry |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
 scores=[]
 for k in sorted(a):
  r=a[k] if j==4 else a[k]['fixed'][j]
  scores.append(r['step'])
  s+=f"| {k} | {r['epoch']} | "+' | '.join(f'{r[x]:.3f}' for x in ['step','prefix','pre','post','rho','eta'])+' |\n'
 if j<4:assert max(scores)-min(scores)<.001
s+='\n## E3 state recognition\n\nThe first four columns score post-update mass against one-vs-rest state targets. The last two score fresh share within the corresponding true current state.\n\n| Epoch | Fresh U | Persistent U | Fresh R | Persistent R | Fresh within U | Fresh within R |\n|---|---:|---:|---:|---:|---:|---:|\n'
for r in a['E3']['fixed']+[a['E3']]:
 s+=f"| {r['epoch']} | "+' | '.join(f'{v:.2f}' for v in r['state_auc']+r['conditional_age_auc'])+' |\n'
print(s)
(out/'README.md').write_text(s)
(out/'index.json').write_text(json.dumps(d,indent=2,allow_nan=False))
p=root/'README.md';p.write_text(p.read_text().replace('| Pending |','| [Complete, VAL only](result/README.md) |'))