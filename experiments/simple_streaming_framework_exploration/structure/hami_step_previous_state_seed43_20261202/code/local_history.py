from pathlib import Path
import json,hashlib,numpy as np
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');base=root.parents[1];arm='HaMIStepPreviousState';rows=[];controls=[]
def auc(y,s):
 order=np.argsort(s,kind='stable');y=np.asarray(y)[order];s=np.asarray(s)[order];ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];pos=np.diff(np.r_[0,np.cumsum(y)[ends-1]]);neg=np.diff(np.r_[0,ends])-pos
 return float(np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/(y.sum()*(len(y)-y.sum())))
def pair(s,pos,neg):return auc(np.r_[np.ones(pos.sum(),int),np.zeros(neg.sum(),int)],np.r_[s[pos],s[neg]])
for domain in ['Logic','Factuality']:
 refpath=root/'result'/arm/(domain+'.json')
 if not refpath.exists():continue
 ref=json.loads(refpath.read_text());p=root/'runtime/returned'/domain/arm/'test.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['prediction_SHA256']
 with np.load(p,allow_pickle=False)as z:
  h=z['prior'].astype(bool);r=dict(domain=domain,configuration=arm,history='Any earlier retained Prefix1, current excluded, full positive pool fixed',levels={})
  for level,key in [('step','y'),('prefix','c')]:
   y=z[key].astype(bool);s=z[level];neg=~y;pre=neg&~h;post=neg&h;v=dict(overall=pair(s,y,neg),A_pre=pair(s,y,pre),A_post=pair(s,y,post),positive_pool=int(y.sum()),negative_pre=int(pre.sum()),negative_post=int(post.sum()))
   assert abs(v['overall']-ref['metrics'][level]['AUROC'])<1e-12
   assert abs((v['A_pre']*pre.sum()+v['A_post']*post.sum())/neg.sum()-v['overall'])<1e-12;r['levels'][level]=v
  y=z['y'].astype(bool);c=z['c'].astype(bool);r['U_R_prefix_post']=pair(z['prefix'],~y&c,~y&~c&h)
  identity={k:z[k].copy()for k in ['position_id','y','c','prior']}
 (root/'result'/arm/('HISTORY_DIAGNOSTICS.'+domain+'.json')).write_text(json.dumps(r,indent=2)+'\n');rows.append(r)
 for name,record,path in [
  ('Fixed exponential',base/'fixed_exponential_seed43_20261130/result'/(domain+'.json'),Path('experiments/a2_without_error_memory_20261130/runtime/returned')/domain/'A2/test.npz'),
  ('Previous-state conditioned',base/'structure/previous_state_conditioned_seed43_20261130/result'/(domain+'.json'),base/'structure/previous_state_conditioned_seed43_20261130/runtime/returned'/domain/'SimpleStreaming/test.npz'),
  ('HaMI Step + fixed Prefix',base/'readout/hami_step_fixed_prefix_seed43_20261201/result'/(domain+'.json'),base/'readout/hami_step_fixed_prefix_seed43_20261201/runtime/returned'/domain/'HaMIStepFixedPrefix/test.npz')]:
  ref=json.loads(record.read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['prediction_SHA256']
  with np.load(path,allow_pickle=False)as z:
   assert all(np.array_equal(z[k],identity[k])for k in identity)
   v=dict(domain=domain,configuration=name,source=record.as_posix(),source_SHA256=hashlib.sha256(record.read_bytes()).hexdigest(),prediction_SHA256=ref['prediction_SHA256'],levels={})
   for level,key in [('step','y'),('prefix','c')]:
    y=z[key].astype(bool);s=z[level];neg=~y;pre=neg&~h;post=neg&h;data=dict(overall=pair(s,y,neg),A_pre=pair(s,y,pre),A_post=pair(s,y,post));assert abs(data['overall']-ref['metrics'][level]['AUROC'])<1e-12;v['levels'][level]=data
  controls.append(v)
(root/'runtime/HISTORY_COMPARISON.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows))
(root/'result/CONTROL_HISTORY_REFERENCE.json').write_text(json.dumps(controls,indent=2)+'\n')
