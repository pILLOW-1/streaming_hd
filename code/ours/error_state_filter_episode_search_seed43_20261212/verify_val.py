import torch,sys,hashlib,json,numpy as np,os
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score
r=Path('/workspace/qwen_relation/results/error_state_filter_episode_search_seed43_20261212')
s=Path('/workspace/streaming_hd/ours/error_state_filter_episode_search_seed43_20261212')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rd=lambda p:json.loads(p.read_text())
cfg=rd(s/'config.json')
assert sha(s/'SPLIT.json')==cfg['split_sha256']
plan=rd(s/'SPLIT.json')
def check(dom):
 layer=48 if dom=='Logic' else 47
 b=r/dom/'EpisodeSearch'
 rows=[p for p in plan['domains'][dom]['records'] if p['split']=='val']
 ids=[p['sample_id']+':'+str(i) for p in rows for i in p['retained_original_step_ids']]
 y,c=[np.array([v for p in rows for v in p[name]],bool) for name in ['step_hallucination','prefix_hallucination']]
 h=np.concatenate([np.maximum.accumulate([False]+p['prefix_hallucination'][:-1]) for p in rows]).astype(bool)
 assert len(set(ids))==len(ids)==len(y)==len(c)
 result={}
 for i in range(1,65):
    leaf=b/('layer_%02d'%i)
    if i==layer:
        file=r.parent/cfg['prior']/(dom+'Episode.best.pt')
        rec=rd(file.parent/(dom+'.json'))
    else:
        if not (leaf/'DONE.json').exists():continue
        file=leaf/'fit.best.pt'
        rec=rd(leaf/'DONE.json')
    assert rec['verified'] and rec['domain']==dom and rec['layer']==i
    obj=torch.load(file,map_location='cpu',weights_only=False)
    assert np.array_equal(obj['keys'],ids) and np.array_equal(obj['y'],y) and np.array_equal(obj['c'],c)
    q,p=obj['pred']
    assert np.isfinite(q+p).all() and (p>=q-1e-6).all() and (q>=0).all() and (p<=1).all()
    item=rec['episode']
    ap=[];ll=[]
    for label,target,score in [('step',y,q),('prefix',c,p)]:
        val=[100*roc_auc_score(target[m],score[m]) for m in [np.ones_like(h),target|~h,target|h]]
        assert max(abs(np.array(val)-item[label]))<1e-6
        ap.append(average_precision_score(target,score))
        ll.append(np.log(np.where(target,score,1-score).clip(1e-10,1)).mean())
    rank=[(item['step'][0]+item['prefix'][0])/2,float(np.mean(ap)),float(np.mean(ll))]
    assert max(abs(np.array(rank)-obj['best']['rank']))<1e-6 and obj['best']['epoch']==item['epoch']
    result[i]=dict(item,rank=rank,sha=sha(file))
 if len(result)==64:
    best=max(result,key=lambda i:(result[i]['rank'],-i))
    out=dict(domain=dom,layer=best,candidates=result,positions=len(ids),verified=True,scope='VAL_ONLY')
    t=r/(dom+'.pending')
    t.write_text(json.dumps(out,allow_nan=False))
    t.replace(r/(dom+'.json'))
    print(dom,best,result[best]['step'],result[best]['prefix'],flush=True)
 else:print(dom,'pending',len(result),flush=True)
for dom in sys.argv[1:]:
 if not (r/(dom+'.json')).exists():check(dom)
