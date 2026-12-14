from pathlib import Path
import hashlib,json
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
dest=Path(__file__).resolve().parent.parent
for f,v in read(dest/'runtime/control/STAGED.json').items():
 assert hashlib.sha256((dest/'code'/f).read_bytes()).hexdigest()==v
domains=['Logic','Factuality','Science']
res={}
for d in domains:
 ref=read(dest.parent/f'error_state_filter_current_step_wd1e2_seed43_20261209/result/{d}.CurrentStepFilterWD1e2.json')
 r=read(dest/f'runtime/{d}.json') if d!='Science' else read(dest.parent/'science_slow05_test_seed43_20261214/result/index.json')
 assert r['positions']==ref['positions'] and r['domain']==d and r['rate']==.05
 assert r['source']==ref['prediction_sha256'] and r['checkpoint']==ref['selection']['checkpoint_sha256']
 assert r['sha']!=r['source'] and len(r['sha'])==64
 for key in ['step','prefix']:
  h=ref['decomposition'][key]
  base=[100*x for x in (ref['metrics'][key]['AUROC'],h['A_pre'],h['A_post'])]
  v=r[key]
  assert all(0<=x<=100 for x in v)
  assert abs(v[0]-(1-h['r'])*v[1]-h['r']*v[2])<1e-7
  delta=[0.0 if abs(a-b)<1e-10 else a-b for a,b in zip(v,base)]
  if key=='step':assert max(map(abs,delta))<1e-7
  r[key+'_base']=base
  r[key+'_delta_pp']=delta
 res[d]=r
out=['# Qwen TEST · Event rates scaled to 5%','','Original frozen Step. All positives are compared with negatives split by earlier retained Prefix history. Science is from the archived evaluation. Macro averages weight each domain equally.','']
for key in ['step','prefix']:
 for i,title in enumerate(['overall','pre','post']):
  out+=['## '+key.title()+' '+title+' AUROC (%)','','| Configuration | Logic | Fact | Science | Mean |','|---|---:|---:|---:|---:|']
  for name,suffix in [('WD','_base'),('slow05',''),('Change (pp)','_delta_pp')]:
   a=[res[d][key+suffix][i] for d in domains]
   out.append('| '+name+' | '+' | '.join(f'{x:.2f}' for x in a+[sum(a)/3])+' |')
  out+=['']
print('\n'.join(out))
(dest/'result/index.json').write_text(json.dumps(dict(order=['overall','pre','post'],domains=res),indent=2,allow_nan=False),encoding='utf8')
(dest/'result/README.md').write_text('\n'.join(out)+'\n',encoding='utf8')

