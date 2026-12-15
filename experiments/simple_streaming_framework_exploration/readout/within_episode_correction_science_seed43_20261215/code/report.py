from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
for n,h in json.loads((root/'runtime/control/STAGED.json').read_text()).items():
 assert hashlib.sha256((root/'code'/n).read_bytes()).hexdigest()==h
d=json.loads((root/'runtime/Science.json').read_text())
r=d['results']
assert d['n_episodes']==1253 and d['n_pairs']==12022 and list(r)==['WD','D1','D2','D3']
assert abs(r['WD']['within']-54.22079034212558)<1e-5 and abs(r['WD']['global_auc']-57.8532975)<1e-5
s=f"""# Qwen Science layer 47, VAL diagnostics (%)

Each fit used {d['n_train']:,} training anchors. Global correction AUROC compares 2,897 corrections to 16,152 continuations. Within-episode accuracy covers 1,253 corrections with an earlier eligible continuation. Average win rates over all 12,022 pairs within episodes first, then equally across episodes. Ties count half. Epochs were selected on this same within-episode metric. No TEST.

| Probe | Epoch | Global AUROC | Within episode | Real rise | Control rise | Gap (pp) | Matched level | Matched change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for k,x in r.items():
 if k!='WD':assert x['within']==max(x['trace']) and x['epoch']==1+x['trace'].index(x['within'])
 s+=f"| {k} | {x.get('epoch','fixed')} | "+' | '.join(f'{x[m]:.2f}' for m in ['global_auc','within','real','control','gap','matched','change'])+' |\n'
s+=f"""
Matched comparisons cover {d['matched_episodes']} corrections in {d['matched_trajectories']} trajectories with {d['matched_pairs']:,} matched pairs. For each correction and its last eligible earlier continuation, use other trajectories still unresolved at the same age and lag, with the same log2 bins for retained position plus one and both token lengths. Each correction receives equal weight. A control can recover later.

Real and control rise measure the fraction of later scores above their respective earlier scores. Matched level ranks the correction above its control. Matched change compares score differences over the same lag. WD uses probabilities, trained probes use logits. Rankings of changes can depend on the score scale. These diagnostics do not evaluate a new Prefix detector.
"""
print(s);(root/'result/index.json').write_text(json.dumps(d,indent=2,allow_nan=False));(root/'result/README.md').write_text(s)
p=root/'README.md';p.write_text(p.read_text().replace('| Pending |','| [Complete on VAL](result/README.md) |'))