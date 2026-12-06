"""Independent saved-only validation. Never calls the detector."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/fixed_exponential_trajectory_batch_seed43_20261206');ARM='FixedExponentialTrajectoryBatch'
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(domain):
    out=ROOT/domain/ARM;record=rd(out/'TEST_COMPLETE.json');plan=rd(HERE/'SPLIT.json');rows=[r for r in plan['domains'][domain]['records'] if r['split']=='test']
    keys=np.asarray([r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]);ys=np.asarray([v for r in rows for v in r['step_hallucination']]);cs=np.asarray([v for r in rows for v in r['prefix_hallucination']])
    candidate=[rd(out/f'layer_{i:02d}/DONE.json') for i in range(1,65)]
    rank=lambda r:(r['metrics']['mean_AUROC'],r['metrics']['mean_AP'],-r['metrics']['mean_BCE'])
    best=max(candidate,key=rank);assert best['layer']==record['selection']['layer'] and best['epoch']==record['selection']['epoch']
    frozen=rd(out/'FROZEN.json');assert frozen==record['selection'];assert sha(out/f"layer_{best['layer']:02d}"/'best.pt')==best['checkpoint_sha256']
    path=out/'test.npz';assert sha(path)==record['prediction_sha256']
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z['position_id'],keys) and np.array_equal(z['y'],ys) and np.array_equal(z['c'],cs)
        assert len(set(keys))==len(keys) and np.isfinite(z['probability']).all()
        assert np.allclose(z['probability'].sum(1),1,rtol=1e-5,atol=2e-6)
        assert np.all(z['step']<=z['prefix']+2e-6)
        metrics={};decomposition={};history=[]
        for row in rows:
            seen=False
            for value in row['prefix_hallucination']:history.append(seen);seen=seen or value==1
        history=np.asarray(history,dtype=bool)
        for level,y in [('step',ys),('prefix',cs)]:
            score=z[level];metrics[level]=dict(AUROC=float(roc_auc_score(y,score)),AP=float(average_precision_score(y,score)))
            for metric,value in metrics[level].items():assert abs(value-record['metrics'][level][metric])<1e-9
            pos=y==1;pre=(y==0)&~history;post=(y==0)&history
            def auc(neg):
                if not neg.any() or not pos.any():return None
                return float(roc_auc_score(np.r_[np.ones(pos.sum()),np.zeros(neg.sum())],np.r_[score[pos],score[neg]]))
            a,b=auc(pre),auc(post);weight=float(post.sum()/(pre.sum()+post.sum()))
            if a is not None and b is not None:assert abs((1-weight)*a+weight*b-metrics[level]['AUROC'])<1e-9
            decomposition[level]=dict(A_pre=a,A_post=b,r=weight,n_positive=int(pos.sum()),n_negative_pre=int(pre.sum()),n_negative_post=int(post.sum()),history='strictly earlier retained Prefix=1; fixed full positive pool')
    result=dict(status='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED',model='qwen3_8_27b',domain=domain,configuration=ARM,metrics=record['metrics'],decomposition=decomposition,selection=best,positions=len(keys),split_seed=43,training_seed=42,split_sha256=sha(HERE/'SPLIT.json'),prediction_sha256=record['prediction_sha256'],source_sha256={f.name:sha(f) for f in HERE.glob('*.py') if f.name!='control.py'},checks=dict(all64_candidates=True,global_VAL_selection=True,ids_labels_coverage=True,finite_valid_NUR=True,independent_AUROC_AP=True,TEST_model_replays=0,additional_model_replay_requirement='WAIVED_BY_DIRECT_HUMAN'))
    p=out/'INDEPENDENT_ACCEPTANCE.json';p.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':run(sys.argv[1])
