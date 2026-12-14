import control as c,hashlib
r=c.STATE.parent
p=r/'result'
domains=['Logic','Factuality','Science']
ds=[d for d in domains if (p/(d+'.json')).exists()]
assert ds
z={};index={}
for d in ds:
 f=p/(d+'.json')
 v=c.read(f)['OP']
 a=c.read(r.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/'result'/(d+'.CurrentStepFilterWD1e2.json'))
 assert a['positions']==v['n'] and a['split_sha256']==c.read(r/'config.json')['split_sha256']
 rows=v['val_by_depth']
 assert [x[0] for x in rows]==list(range(1,65))
 win=max(rows,key=lambda x:(x[3]['mean_AUROC'],x[3]['mean_AP'],-x[3]['mean_BCE']))
 assert win[0]==v['layer'] and win[1]==v['selection']['epoch']
 prev={}
 for h in ['step','prefix']:
  assert abs(v['val'][h]['AUROC']-win[3][h+'_AUROC'])<1e-7
  prev[h]=dict(a['decomposition'][h],AUROC=a['metrics'][h]['AUROC'])
  assert abs(prev[h]['r']-v['test'][h]['r'])<1e-8
 z[d]=[prev,v['test']]
 index[d]=dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),positions=v['n'],layer=win[0],epoch=win[1])
c.write(p/'index.json',index)
text=['# Order-preserving filter on Qwen','', 'TEST results in percent. Changes in percentage points use unrounded scores. Both detectors use current-step heads with weight decay 0.01 and independent VAL selection.','']
for h in ['step','prefix']:
 for metric in ['AUROC','A_pre','A_post']:
  text.extend(['## '+h.title()+' '+metric.replace('_',' '),'','| Configuration | Logic | Fact | Science |','|---|---:|---:|---:|'])
  for i,label in enumerate(['WD 0.01','Order-preserving','Change (pp)']):
   row=[]
   for d in domains:
    if d not in z:row.append('');continue
    u,v=[100*t[h][metric] for t in z[d]]
    row.append([f'{u:.2f}',f'{v:.2f}',f'{v-u:+.2f}'][i])
   text.append('| '+label+' | '+' | '.join(row)+' |')
  text.append('')
text+=['## Selected checkpoints','']+[f"- {d} layer {t['layer']}, epoch {t['epoch']}, {t['positions']} positions" for d,t in index.items()]
text+=['','All positives are shared. Negatives split by whether an earlier retained Prefix was positive. Saved-score checks include coverage, labels, pair counts, AUROC decomposition and the 64-layer VAL ranking. Additional replay waived by user.']
(p/'RESULTS.md').write_text('\n'.join(text)+'\n')
f=r/'README.md'
f.write_text(f.read_text().split('In progress.')[0].split('Verified domains')[0].rstrip()+'\n\nVerified domains include '+', '.join(ds)+'. See [results](result/RESULTS.md).\n')
