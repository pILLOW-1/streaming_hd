from pathlib import Path
import json,hashlib,numpy as np
base=Path('experiments/simple_streaming_framework_exploration');rows=[]
def auc(y,s):
 order=np.argsort(s,kind='stable');y=np.asarray(y)[order];s=np.asarray(s)[order];ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];pos=np.diff(np.r_[0,np.cumsum(y)[ends-1]]);neg=np.diff(np.r_[0,ends])-pos;return float(np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/(y.sum()*(len(y)-y.sum())))
def pair(s,pos,neg):return auc(np.r_[np.ones(pos.sum(),int),np.zeros(neg.sum(),int)],np.r_[s[pos],s[neg]])
configs=[('Fixed exponential',Path('experiments/a2_without_error_memory_20261130/runtime/returned'),'A2',base/'fixed_exponential_seed43_20261130'),('Dual-head PoE',base/'structure/history_poe_seed43_20261201/runtime/returned','HistoryPoE',base/'structure/history_poe_seed43_20261201'),('Prefix-only PoE',base/'structure/prefix_history_poe_seed43_20261201/runtime/returned','PrefixHistoryPoE',base/'structure/prefix_history_poe_seed43_20261201')]
for domain in ['Logic','Factuality']:
 expected=None
 for name,returned,arm,record in configs:
  path=returned/domain/arm/'test.npz';ref=json.loads((record/'result'/f'{domain}.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['prediction_SHA256']
  with np.load(path,allow_pickle=False)as z:
   current={k:z[k]for k in ['position_id','y','c','prior']}
   if expected is None:expected=current
   else:assert all(np.array_equal(current[k],expected[k])for k in current),'Prediction ID/label/history disagreement'
   y=z['y'].astype(bool);c=z['c'].astype(bool);h=z['prior'].astype(bool);result={'domain':domain,'configuration':name,'history':'Any earlier retained Prefix=1; excludes current; full positive pool fixed','prediction_SHA256':ref['prediction_SHA256'],'levels':{}}
   for level,label in [('step',y),('prefix',c)]:
    s=z[level];pos=label;neg=~label;data={'overall':pair(s,pos,neg),'A_pre':pair(s,pos,neg&~h),'A_post':pair(s,pos,neg&h),'positive_pool':int(pos.sum()),'negative_pre':int((neg&~h).sum()),'negative_post':int((neg&h).sum())};assert abs(data['overall']-ref['metrics'][level]['AUROC'])<1e-12
    if name=='Fixed exponential':assert all(abs(data[k]-ref['history_diagnostics'][level][k])<1e-12 for k in ['overall','A_pre','A_post'])
    assert abs((data['negative_pre']*data['A_pre']+data['negative_post']*data['A_post'])/(data['negative_pre']+data['negative_post'])-data['overall'])<1e-12;result['levels'][level]=data
   result['U_R_prefix_post']=pair(z['prefix'],~y&c,~y&~c&h)
  rows.append(result)
  if name!='Fixed exponential':
   (record/'result'/f'HISTORY_DIAGNOSTICS.{domain}.json').write_text(json.dumps(result,indent=2)+'\n')
Path('tmp/POE_HISTORY_COMPARISON_20261201.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows))
