import json
from pathlib import Path
data=json.loads(Path('result/index.json').read_text())
out=['# Post-repair state evidence on Qwen VAL','','A positive is unresolved and a negative is recovered. All rows have a prior positive Prefix and no current Step error. State AUROC differs from Prefix A_post. No TEST or replay.','','## All eligible positions','','| Domain | WD | Linear | Combined |','|---|---:|---:|---:|']
def fmt(a):return ' | '.join(f'{i:.2f}' for i in a)
for d in data:out.append('| '+d['domain']+' | '+fmt(d['state'])+' |')
for field in ['matched','conditional','missed_matched']:
 out+=['','## '+field.replace('_',' '),'','| Domain | Lag | Matched recovered rows | Pairs | WD | Linear | Combined |','|---|---|---:|---:|---:|---:|---:|']
 for d in data:
    for k,v in d['rows'].items():
        n,p,a=v[field]
        label={'3':'3-5','6':'6+'}.get(k,k)
        out.append(f"| {d['domain']} | {label} | {n} | {p} | "+fmt(a)+' |')
out+=['','Matched comparisons use position, length and prior positive count bins. Conditional also matches WD probability bins of width 0.1. Missed restricts recovered examples to WD >= 0.5 at correction. Repeated controls and correlated steps mean pair counts are not independent sample sizes. Later groups select longer surviving episodes.','','No consistent gain across domains. Science improves slightly in the aggregate, with little incremental signal after matching. The fixed sum is a diagnostic and has no independence guarantee.']
Path('result/README.md').write_text('\n'.join(out)+'\n')
p=Path('README.md')
s=p.read_text().split('## Step AUROC')[0].replace('Prepared.','[Three VAL diagnostics complete](result/README.md). TEST excluded.')
p.write_text(s+'\nStep and full Prefix are not evaluated for the probe. The check uses archived WD probabilities in order (new error, unresolved without new error, no unresolved error). Science was rescored from saved VAL probe logits after correcting the WD column sum. The superseded first summary is excluded.\n')
