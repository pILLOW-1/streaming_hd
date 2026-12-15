from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parents[1]
for k,h in json.loads((root/'runtime/control/STAGED.json').read_text()).items():
 assert hashlib.sha256((root/'code'/k).read_bytes()).hexdigest()==h
d=json.loads((root/'runtime/Science.json').read_text())
assert d['counts']==[6623,2969,17032,2885,9718] and abs(d['wd_state']-64.29461)<.001
a=d['results'];assert list(a)==['D1','D2','D3','D4']
s="""# Qwen Science layer 47, diagnostic VAL AUROC (%)

All four probes target the preceding retained position at evaluation. The 39,227 pairs have 6,623 never-wrong, 2,969 fresh U, 17,032 persistent U, 2,885 fresh R and 9,718 persistent R targets. The archived WD score for U versus R is 64.29 on these targets. This comparison excludes never-wrong targets. It is not Prefix A_post.

Class probes use total U probability minus total R probability for state and the conditional fresh share within each state for age. Regression uses the difference of log-age predictions for state and negated log age for freshness. The same freshness scores rank correction or re-entry at the following retained position with Step zero. D2 and D3 see that position's content. The evaluation split also selects the epoch. No TEST.

"""
for i,title in enumerate(['All eligible pairs','Same retained index and log2 length bins for both steps','Also same previous WD Prefix probability decile (fixed 0.1 bins)']):
 s+='## '+title+'\n\n| Arm | Epoch | U vs R | Fresh U | Fresh R | Correction | Re-entry |\n|---|---:|---:|---:|---:|---:|---:|\n'
 for k,x in a.items():
  assert [x['n'],x['nU'],x['nR']]==[39227,19049,12054]
  s+=f"| {k} | {x['epoch']} | "+' | '.join(f'{x[v][i]:.2f}' for v in ['state','freshU','freshR','correction','reentry'])+' |\n'
 s+='\n'
s+='Matched AUROC pools positive-negative pairs within strata, weighting each pair equally. Different strata change which pairs qualify. This does not establish conditional independence or an online improvement.\n'
print(s)
(root/'result/README.md').write_text(s)
(root/'result/index.json').write_text(json.dumps(d,indent=2,allow_nan=False))
p=root/'README.md';p.write_text(p.read_text().replace('| Pending |','| [Complete on VAL](result/README.md) |'))