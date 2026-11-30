from pathlib import Path
import json,hashlib,sys,os
import numpy as np
from sklearn.metrics import log_loss
W=Path(__file__).resolve().parent;C=json.loads((W/'CONFIG.json').read_text());R=Path(C['run']);domain=sys.argv[1];sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();public=Path(C['accept_source']);assert sha(public)==C['accept_source_SHA256'];text=public.read_text().replace("ROOT=Path(sys.argv[1])","ROOT=Path("+repr(str(R/'checkpoints'))+")").replace("ROOT/'code/SPLIT.json'","Path("+repr(C['split'])+")").replace("out=ROOT/(","out=Path("+repr(str(R))+")/(");sys.argv=[str(public),str(R),domain];ns={'__name__':'independent_conditioned_cpu','__file__':str(public)};exec(compile(text,str(public),'exec'),ns)
accepted=ns['accepted'];assert len(accepted)==1;row=accepted[0];base=R/'checkpoints'/domain/'SimpleStreaming';completion=json.loads((base/'TEST_COMPLETE.json').read_text());split=json.loads(Path(C['split']).read_text());vals=[r for r in split['domains'][domain]['records']if r['split']=='val'];vy=np.asarray([v for r in vals for v in r['step_hallucination']]);vc=np.asarray([v for r in vals for v in r['prefix_hallucination']]);bce_checks=[]
for layer in range(1,65):
 leaf=base/f'layer_{layer:02d}';done=json.loads((leaf/'DONE.json').read_text())
 with np.load(leaf/'val.npz',allow_pickle=False)as z:
  p=z['probability'];bce=.5*(log_loss(vy,np.clip(p[:,0],1e-15,1-1e-15),labels=[0,1])+log_loss(vc,np.clip(p[:,:2].sum(1),1e-15,1-1e-15),labels=[0,1]))
 assert abs(bce-done['metrics']['mean_BCE'])<1e-12;bce_checks.append(dict(layer=layer,mean_BCE=float(bce)))
metrics={}
with np.load(base/'test.npz',allow_pickle=False)as z:
 for level,label in [('step','y'),('prefix','c')]:
  y=z[label].astype(int);s=z[level].astype(float);t=completion['thresholds'][0 if level=='step'else 1];flag=s>t;tp=int(np.sum(flag&(y==1)));fp=int(np.sum(flag&(y==0)));tn=int(np.sum(~flag&(y==0)));fn=int(np.sum(~flag&(y==1)));order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order];ends=np.r_[np.flatnonzero(np.diff(ss)!=0)+1,len(s)];tps=np.r_[0,np.cumsum(ys)[ends-1]];fps=np.r_[0,ends]-tps;tpr=float(np.max((tps/y.sum())[fps/(len(y)-y.sum())<=.01]));m=dict(AUROC=ns['auc'](y,s),AP=ns['ap'](y,s),TPR_at_1pct_FPR=tpr,ACC=(tp+tn)/len(y),F1=2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else 0,precision=tp/(tp+fp)if tp+fp else 0,recall=tp/(tp+fn),FPR=fp/(fp+tn),TP=tp,FP=fp,TN=tn,FN=fn,positions=len(y),positive=int(y.sum()),threshold=t)
  for k in ['AUROC','AP','TPR_at_1pct_FPR','ACC','F1','precision','recall','FPR']:assert abs(m[k]-completion['metrics'][level][k])<1e-12,(level,k,m[k],completion['metrics'][level][k])
  metrics[level]=m
row.update(status='INDEPENDENT_CETUS_CPU_ACCEPTED',method='simple_streaming_previous_state_conditioned',model='qwen3_8_27b',configuration='previous_state_conditioned',execution_id=C['experiment_id'],metrics=metrics,all_candidate_BCE_recomputed=True,candidate_BCE=bce_checks,CPU_acceptance_PBS_id=os.environ.get('PBS_JOBID'),source_manifest_SHA256=C['source'][domain]['manifest_SHA256'],frozen_worker_SHA256=C['source_worker_SHA256'],no_original_A2_resume=True)
(R/'reports'/('ACCEPTANCE.'+domain+'.json')).write_text(json.dumps(row,indent=2)+'\n');(R/'result'/(domain+'.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
