from pathlib import Path
import json,hashlib
d=Path(__file__).resolve().parent.parent
def rd(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rr=d/'runtime'
ctrl=rr/'control'
for k,h in rd(ctrl/'STAGED.json').items():assert sha(d/'code'/k)==h
assert sha(d/'code'/'resume.py')=='3e34973fe6f3153b62ef84adc79118cba3a0ed63ef07360e8ed3f01cce347586'
domains=['Logic','Factuality','Science']
arms='control matched_current matched_open matched_change return_only return_joint'.split()
info={}
for name in domains:
 p=rr/(name+'.json')
 a=rd(p)
 ref=rd(d.parent/'hidden_state_correction_readout_seed43_20261214'/'runtime'/p.name)
 r=ref['results']['correction']
 assert (a['domain'],a['layer'],a['val'],a['positive'])==(name,ref['layer'],r['n_val'],r['pos_val'])
 assert set(a['results'])==set(arms)
 assert all(0<=v<=100 for row in a['results'].values() for v in row.values())
 info[name]=dict(a,sha256=sha(p))
out=['# Qwen correction readout on VAL','', 'A correction is a transition from positive to negative Prefix on a Step-negative position. Each control uses the same retained positions in its domain. No TEST, no repeated inference. These are event diagnostics only.','']
for m in ['auc','age','matched','within']:
 out.extend(['## '+dict(auc='All eligible pairs',age='Equal previous error duration',matched='Equal duration and binned length and position',within='Within trajectory')[m]+' (%)','','| Probe | Logic | Fact | Science |','|---|---:|---:|---:|'])
 for arm in arms:
  out.append('| '+arm+' | '+' | '.join('%.2f'%v['results'][arm][m] for v in info.values())+' |')
 out.append('')
out+=['Only aggregate scores and row counts were retained. No paired confidence intervals. VAL has been reused for exploration. The matched comparison reweights eligible pairs. It does not identify individual corrected claims.']
(d/'result'/'README.md').write_text('\n'.join(out)+'\n',encoding='utf8')
(d/'result'/'index.json').write_text(json.dumps(dict(scope='VAL diagnostic only',domains=info,code=dict(rd(ctrl/'STAGED.json'),science_resume=sha(d/'code'/'resume.py'))),indent=2)+'\n',encoding='utf8')
print('\n'.join(out[:26]))


