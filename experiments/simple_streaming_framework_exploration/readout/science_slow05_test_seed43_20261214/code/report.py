from pathlib import Path
import hashlib,json,math
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
dest=Path(__file__).resolve().parent.parent
ref=read(dest.parent/'error_state_filter_current_step_wd1e2_seed43_20261209/result/Science.CurrentStepFilterWD1e2.json')
for f,v in read(dest/'runtime/control/STAGED.json').items():
 assert hashlib.sha256((dest/'code'/f).read_bytes()).hexdigest()==v
r=read(dest/'runtime/Science.json')
assert r['positions']==ref['positions']==32454 and r['domain']=='Science' and r['rate']==0.05
assert r['source']==ref['prediction_sha256'] and r['checkpoint']==ref['selection']['checkpoint_sha256']
assert r['sha']!=r['source'] and len(r['sha'])==64
out=['# Qwen Science TEST · 5% event rates','','Frozen layer 47, epoch 3. Only the event heads were evaluated. Step scores came from the original archive. All positives were compared to negatives split by whether an earlier retained Prefix was positive. This is a post-hoc comparison on an existing benchmark.','']
for key in ['step','prefix']:
 h=ref['decomposition'][key]
 base=[100*x for x in (ref['metrics'][key]['AUROC'],h['A_pre'],h['A_post'])]
 v=r[key]
 assert all(0<=x<=100 for x in v)
 assert abs(v[0]-(1-h['r'])*v[1]-h['r']*v[2])<1e-7
 delta=[a-b for a,b in zip(v,base)]
 if key=='step':assert max(map(abs,delta))<1e-7
 print(key,base,v,delta)
 r[key+'_delta_pp']=delta
 out+=['## '+key.title()+' AUROC (%)','','| Configuration | Science | Science pre | Science post |','|---|---:|---:|---:|']
 for title,row in [('WD',base),('slow05',v),('Change (pp)',delta)]:
  out.append('| '+title+' | '+' | '.join(f'{x:.2f}' for x in row)+' |')
 out+=['']
r['order']=['overall','pre','post']
(dest/'result/index.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf8')
(dest/'result/README.md').write_text('\n'.join(out)+'\n',encoding='utf8')
