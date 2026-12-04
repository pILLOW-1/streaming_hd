"""Saved-only TEST AUROC decomposition; no training, inference or model loading."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

MODELS=['qwen3_8_27b','deepseek_r1_distill_llama_8b','gemma_4_31b_it']
DOMAINS=['Math','Science','Logic','Multi-hop','Factuality']
ALIASES={'saplma':'SAPLMA','streaming':'Streaming','globalmean':'Global Mean','global_mean':'Global Mean','global mean':'Global Mean','hami':'HaMI','icr':'ICR Probe','icr_probe':'ICR Probe','icr probe':'ICR Probe','llmcheck':'LLM-Check','llm_check':'LLM-Check','llm-check':'LLM-Check'}
RUN_NAMES=['qwen_baselines_labels_seed43_20261128','ds_gemma_baselines_labels_seed43_20261130','qwen_logic_fact_random622_seed43_20261128','hami_prefix_baselines_seed43_20261203']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(s,y):
 s=np.asarray(s,float);y=np.asarray(y,int)
 if not len(s) or not y.any() or y.all():return None
 _,inv=np.unique(s,return_inverse=True);n=np.bincount(inv,weights=y==0);p=np.bincount(inv,weights=y==1)
 return float((p*(np.cumsum(n)-n+.5*n)).sum()/(n.sum()*p.sum()))
def identity(r,filename=''):
 model=r.get('model','qwen3_8_27b');parts=filename.removesuffix('.json').split('.')
 domain=r.get('domain') or next((x for x in parts if x in DOMAINS),None)
 arm=r.get('arm') or (parts[-1] if parts else '')
 level=r.get('level') or arm.rsplit('_',1)[-1]
 method=ALIASES.get(str(r.get('method') or arm.rsplit('_',1)[0]).lower())
 status=str(r.get('status','')).upper()
 if model in MODELS and domain in DOMAINS and level in ['step','prefix'] and method and 'INDEPENDENT' in status and ('ACCEPT' in status or 'PASS' in status):return model,domain,method,level
def self_test():
 s=np.array([.9,.8,.2,.3,.8]);y=np.array([1,0,1,0,0]);post=np.array([0,0,0,1,1],bool)
 pre=(y==0)&~post;po=(y==0)&post;pos=y==1
 a=auc(s[pos|pre],y[pos|pre]);b=auc(s[pos|po],y[pos|po]);r=po.sum()/(po.sum()+pre.sum())
 assert abs(auc(s,y)-((1-r)*a+r*b))<1e-14
 assert auc([1,1],[1,0])==.5
 assert auc([1,2],[1,1]) is None
 print('saved-only decomposition synthetic checks PASS')
def main(project,repo,output):
 runs=project/'experiments/streaming_hd/runs';registry={};excluded=[]
 master=repo/'reports/main_result/result/comparison_random_split_update.json'
 sources=[(master,r) for r in json.loads(master.read_text())['results']]
 for name in RUN_NAMES:
  for f in sorted((runs/name/'result').glob('*.json')):
   if f.stem.lower()=='index':continue
   r=json.loads(f.read_text())
   if isinstance(r,dict):sources.append((f,r))
 for f,r in sources:
  key=identity(r,f.name)
  if not key:continue
  expected=float(r['metrics']['AUROC'])
  if key in registry:assert abs(expected-registry[key][1]['metrics']['AUROC'])<1e-10,('conflicting accepted results',key)
  registry[key]=(f,r)
 histories={};rows=[];missing=[]
 for (model,domain,method,level),(evidence,r) in sorted(registry.items()):
  name=r.get('source_experiment') or evidence.parent.parent.name
  if name not in RUN_NAMES:name='qwen_baselines_labels_seed43_20261128' if model==MODELS[0] else 'ds_gemma_baselines_labels_seed43_20261130'
  roots=[runs/name]+[runs/n for n in RUN_NAMES if n!=name]
  aliases=[k for k,v in ALIASES.items() if v==method];arms=list(dict.fromkeys([a+'_'+level for a in aliases]+[a.upper()+'_'+level for a in aliases]+[a.title()+'_'+level for a in aliases]+[r.get('arm','')]))
  dirs=[]
  for root in roots:
   for a in arms:
    if a:dirs.extend([root/domain/a,root/'checkpoints'/domain/a,root/'checkpoints'/model/domain/a])
   for a in aliases:dirs.extend([root/'fits'/model/domain/a/level,root/'fits'/model/domain/a.title()/level])
  candidates=[]
  for d in dirs:
   for rel in ['test.npz','reports/test_predictions.npz','reports/test.npz','test_predictions.npz']:
    p=d/rel
    if p.is_file() and p not in candidates:candidates.append(p)
  expected_sha=r.get('prediction_SHA256');hit=None;issues=[]
  cache_key=(model,domain)
  if cache_key not in histories:
   lp=project/'assets/labels_seed43'/model/'TEST_LABELS.json';records=json.loads(lp.read_text())['cells'][model+'.'+domain]['records'];h={}
   for rec in records:
    seen=False
    for i,y,c in zip(rec['retained_original_step_ids'],rec['step_hallucination'],rec['prefix_hallucination']):
     pid=f"{rec['sample_id']}:{i}";assert pid not in h;h[pid]=(int(y),int(c),seen);seen=seen or bool(c)
   histories[cache_key]=(h,sha(lp))
  h,label_sha=histories[cache_key]
  for p in candidates:
   try:
    digest=sha(p)
    if expected_sha and digest!=expected_sha:issues.append('prediction hash differs');continue
    with np.load(p,allow_pickle=True) as z:
     ik=next(k for k in ['position_id','position_ids'] if k in z.files);sk=next(k for k in ['scores','score',level,'prob','probs','pred'] if k in z.files)
     ids=[str(x) for x in z[ik]];s=np.asarray(z[sk],float).ravel();assert len(ids)==len(s) and len(ids)==len(set(ids)) and set(ids)==set(h),'ID coverage mismatch';assert np.isfinite(s).all()
     y=np.array([h[i][0 if level=='step' else 1] for i in ids]);post=np.array([h[i][2] for i in ids]);overall=auc(s,y)
     assert abs(overall-r['metrics']['AUROC'])<1e-10,'accepted AUROC mismatch'
     if 'y' in z.files and 'c' in z.files:
      assert np.array_equal(np.asarray(z['y']).ravel(),[h[i][0] for i in ids]),'Step label mismatch'
      assert np.array_equal(np.asarray(z['c']).ravel(),[h[i][1] for i in ids]),'Prefix label mismatch'
     else:
      for lk in ['labels','label','y']:
       if lk in z.files:assert np.array_equal(np.asarray(z[lk]).ravel(),y),'label mismatch'
    hit=(p,digest,s,y,post,overall);break
   except (AssertionError,KeyError,StopIteration,ValueError) as e:issues.append(str(e))
  if hit is None:
   missing.append(dict(model=model,domain=domain,method=method,level=level,reason='accepted prediction not resolved',candidate_count=len(candidates),issues=sorted(set(issues))));continue
  p,digest,s,y,post,overall=hit;pos=y==1;pre=(y==0)&~post;po=(y==0)&post
  apre=auc(s[pos|pre],y[pos|pre]);apost=auc(s[pos|po],y[pos|po]);weight=int(po.sum())/int((y==0).sum())
  delta=abs(overall-((1-weight)*apre+weight*apost)) if apre is not None and apost is not None else None
  assert delta is None or delta<1e-12
  rows.append(dict(model=model,domain=domain,method=method,level=level,n=len(s),n_pos=int(pos.sum()),n_neg_pre=int(pre.sum()),n_neg_post=int(po.sum()),r=weight,A_pre=apre,A_post=apost,AUROC=overall,reconstruction_error=delta,prediction_SHA256=digest,labels_SHA256=label_sha,acceptance_record_SHA256=sha(evidence),acceptance_status=r['status'],selected_layer=r.get('selection',{}).get('layer',r.get('selected_layer')),source_experiment=name))
 out=dict(protocol='corrected seed43 TEST; full fixed positive pool; strictly earlier retained Prefix=1 defines post for both tasks; position-weighted r; no model replay',accepted_registry_count=len(registry),rows=rows,unresolved=missing)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'resolved':len(rows),'unresolved':missing}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--project',type=Path);p.add_argument('--repo',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if a.self_test:self_test()
 else:main(a.project,a.repo,a.output)
