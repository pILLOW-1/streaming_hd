"""Independent numeric acceptance: saved arrays only, no detector/backbone imports."""
import json,hashlib,sys,ast
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1])
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
    order=np.argsort(s,kind='stable');y=np.asarray(y)[order];s=np.asarray(s)[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];pos=np.diff(np.r_[0,np.cumsum(y)[ends-1]]);neg=np.diff(np.r_[0,ends])-pos
    return float(np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/(y.sum()*(len(y)-y.sum())))
def binary_logloss(y,s):
    eps=np.finfo(np.float32).eps;s=np.asarray(s,dtype=np.float32)
    positive=np.clip(s,eps,1-eps);negative=np.clip(1-s,eps,1-eps)
    return float(-np.log(np.where(np.asarray(y).astype(bool),positive,negative).astype(np.float64)).mean())

def ap(y,s):
    order=np.argsort(-s,kind='stable');y=np.asarray(y)[order];s=np.asarray(s)[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];tp=np.cumsum(y)[ends-1]
    return float(np.sum(np.diff(np.r_[0,tp])/y.sum()*(tp/ends)))
def threshold(y,s):
    s=np.asarray(s,dtype=np.float64);order=np.argsort(-s,kind='stable');y=np.asarray(y)[order];s=s[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0)+1,len(y)];tp=np.cumsum(y)[ends-1]
    candidates=[((0.,0.,float(s[0])),float(s[0]))]
    for t,n in zip(tp,ends):
        cut=float(s[n])if n<len(y)else float(np.nextafter(s[-1],-np.inf));candidates.append(((2*t/(y.sum()+n),t/n,cut),cut))
    return max(candidates)[1]
plan=rd(ROOT/'code/SPLIT.json')
def expected(domain,part):
    rows=[r for r in plan['domains'][domain]['records']if r['split']==part]
    return np.asarray([f"{r['sample_id']}:{i}"for r in rows for i in r['retained_original_step_ids']]),np.asarray([x for r in rows for x in r['step_hallucination']]),np.asarray([x for r in rows for x in r['prefix_hallucination']])
accepted=[]
for domain,arm in [(d,a) for d in (sys.argv[2:] or ['Logic','Factuality']) for a in ['UniformTokens','UniformSteps']]:
    root=ROOT/domain/arm;completion=rd(root/'TEST_COMPLETE.json');frozen=rd(root/'FROZEN.json');candidates=[]
    vk,vy,vc=expected(domain,'val');tk,ty,tc=expected(domain,'test')
    for layer in range(1,65):
        leaf=root/f'layer_{layer:02d}';v=rd(leaf/'DONE.json');assert v['layer']==layer and 1<=v['trained_epochs']<=100
        assert sha(leaf/'best.pt')==v['checkpoint_sha256'];assert sha(leaf/'val.npz')==v['val_prediction_sha256']
        with np.load(leaf/'val.npz',allow_pickle=False)as z:
            assert np.array_equal(z['position_id'],vk)and np.array_equal(z['y'],vy)and np.array_equal(z['c'],vc)
            p=z['probability'];assert p.shape==(len(vk),3)and np.isfinite(p).all()and np.allclose(p.sum(1),1,atol=2e-6)
            values={'mean_AUROC':.5*(auc(vy,p[:,0])+auc(vc,p[:,:2].sum(1))),'mean_AP':.5*(ap(vy,p[:,0])+ap(vc,p[:,:2].sum(1))),'mean_BCE':.5*(binary_logloss(vy,p[:,0])+binary_logloss(vc,p[:,:2].sum(1)))}
            for k,x in values.items():assert abs(x-v['metrics'][k])<(1e-7 if k=='mean_BCE' else 1e-12),(domain,layer,k,x,v['metrics'][k])
        epochs=[]
        for log in (ROOT/'logs').glob(f'{domain}.L{layer:02d}.slot*.log'):
            for line in log.read_text().splitlines():
                if not line.startswith('EPOCH '+domain+' '+arm+' '):continue
                head,body=line.split('{',1);parts=head.split()
                assert int(parts[3])==layer
                epochs.append((int(parts[4]),ast.literal_eval('{'+body)))
        assert sorted(e for e,stats in epochs)==list(range(1,v['trained_epochs']+1)),('Missing or repeated fit epochs',domain,layer)
        best_epoch,best_stats=max(epochs,key=lambda row:(row[1]['mean_AUROC'],row[1]['mean_AP'],-row[1]['mean_BCE']))
        assert best_epoch==v['epoch']
        for k in ['mean_AUROC','mean_AP','mean_BCE']:assert best_stats[k]==v['metrics'][k]
        if v['trained_epochs']<100:assert v['trained_epochs']-v['epoch']==10
        candidates.append(v)
    rank=lambda r:(r['metrics']['mean_AUROC'],r['metrics']['mean_AP'],-r['metrics']['mean_BCE'])
    winner=max(candidates,key=rank);selected=completion['selection'];assert selected['layer']==winner['layer']and selected['epoch']==winner['epoch']and selected['checkpoint_sha256']==winner['checkpoint_sha256']
    assert frozen['checkpoint_sha256']==winner['checkpoint_sha256']
    with np.load(root/f"layer_{winner['layer']:02d}"/'val.npz',allow_pickle=False)as z:
        cuts=[threshold(vy,z['probability'][:,0]),threshold(vc,z['probability'][:,:2].sum(1))]
    assert cuts==completion['thresholds']
    assert sha(root/'test.npz')==completion['prediction_sha256'];metrics={}
    with np.load(root/'test.npz',allow_pickle=False)as z:
        assert np.array_equal(z['position_id'],tk)and np.array_equal(z['y'],ty)and np.array_equal(z['c'],tc)
        for level,y in [('step',ty),('prefix',tc)]:
            s=z[level];assert s.shape==y.shape and np.isfinite(s).all()and s.min()>=0 and s.max()<=1+2*np.finfo(np.float32).eps
            metrics[level]={'AUROC':auc(y,s),'AP':ap(y,s),'positions':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum())}
            for k in ['AUROC','AP']:assert abs(metrics[level][k]-completion['metrics'][level][k])<1e-12
        assert np.all(z['prefix']+2e-7>=z['step'])
    row=dict(status='INDEPENDENT_CPU_SAVED_PREDICTION_ACCEPTED',domain=domain,arm=arm,method='SimpleStreaming_'+arm,metrics=metrics,selection=selected,validated_candidates=64,all_candidate_BCE_recomputed=True,validator_SHA256=sha(Path(__file__)),independent_model_replay='WAIVED_BY_DIRECT_HUMAN_2026_10_21',thresholds=cuts,prediction_SHA256=sha(root/'test.npz'),completion_SHA256=sha(root/'TEST_COMPLETE.json'),split_SHA256=sha(ROOT/'code/SPLIT.json'),TEST_model_replayed=False,additional_VAL_inference=False)
    accepted.append(row)
out=ROOT/('reports/INDEPENDENT_ACCEPTANCE.'+sys.argv[2]+'.json' if len(sys.argv)==3 else 'reports/INDEPENDENT_ACCEPTANCE.json');out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(accepted,indent=2)+'\n');print(json.dumps(accepted))

