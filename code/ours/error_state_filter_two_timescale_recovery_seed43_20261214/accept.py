"""Independent saved-only validation. Never calls the detector."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/error_state_filter_two_timescale_recovery_seed43_20261214');ARM='E3'
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def correction_reference(rows):
    indices, targets = [], []
    offset = 0
    for row in rows:
        ids = row['retained_original_step_ids']
        prefix_by_step = dict(zip(ids,row['prefix_hallucination']))
        assert len(prefix_by_step) == len(ids)
        for j,(idx,step) in enumerate(zip(ids,row['step_hallucination'])):
            if step == 0 and prefix_by_step.get(idx - 1) == 1:
                indices.append(offset + j)
                targets.append(int(prefix_by_step[idx] == 0))
        offset += len(ids)
    return np.asarray(indices,dtype=np.int64),np.asarray(targets,dtype=np.int8)


def saved_rho(scores, reference, n):
    indices,labels = reference
    assert scores.shape == (n,) and np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1))
    positive = int(labels.sum())
    negative = len(labels)-positive
    auc = float(roc_auc_score(labels,scores[indices])) if positive and negative else None
    return dict(AUROC=auc,n_correction=positive,n_continuation=negative)


def previous_selected_rho(domain, keys, y, c, reference):
    oldarm = 'CurrentStepFilterWD1e2'
    old = ROOT.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/domain/oldarm
    frozen = old/'FROZEN.json'
    if not frozen.is_file():
        return dict(status='CONTROL_FROZEN_ARCHIVE_UNAVAILABLE',model_replays=0)
    selection = rd(frozen)
    assert selection['arm'] == oldarm and selection['domain']==domain
    meta = dict(layer=selection['layer'],epoch=selection['epoch'],model_replays=0)
    path = old/f"layer_{selection['layer']:02d}"/'val.npz'
    if not path.is_file():
        return dict(status='CONTROL_SELECTED_VAL_ARCHIVE_UNAVAILABLE',**meta)
    assert sha(path) == selection['val_prediction_sha256']
    meta['prediction_sha256'] = selection['val_prediction_sha256']
    with np.load(path,allow_pickle=False) as data:
        assert np.array_equal(data['position_id'],keys) and np.array_equal(data['y'],y) and np.array_equal(data['c'],c)
        if 'rho' not in data.files:
            return dict(status='NOT_SAVED',archive_fields=sorted(data.files),**meta)
        return dict(status='VERIFIED_FROM_SAVED_VAL',**saved_rho(data['rho'],reference,len(keys)),**meta)



def retention_stats(scores,rows):
    off=0
    counts=dict(U=[0,0,0],R=[0,0,0])
    for row in rows:
        last=None
        seen=False
        for y in row['prefix_hallucination']:
            if y!=last:
                hit=False
                last=y
            seen=seen or bool(y)
            correct=(scores[off]>=.5)==bool(y)
            off+=1
            if not seen: continue
            x=counts['U' if y else 'R']
            x[0]+=1
            if not correct:
                x[1]+=1
                if hit:x[2]+=1
            hit=hit or correct
    assert off==len(scores)
    counts['post']=[sum(a) for a in zip(counts['U'],counts['R'])]
    return counts

def run(domain):
    out=ROOT/domain/ARM;record=rd(out/'TEST_COMPLETE.json');plan=rd(HERE/'SPLIT.json');rows=[r for r in plan['domains'][domain]['records'] if r['split']=='test']
    keys=np.asarray([r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]);ys=np.asarray([v for r in rows for v in r['step_hallucination']]);cs=np.asarray([v for r in rows for v in r['prefix_hallucination']])
    candidate=[rd(out/f'layer_{i:02d}/DONE.json') for i in range(1,65)]
    assert all(v['layer'] == i and v['arm'] == ARM and v['domain'] == domain for i,v in enumerate(candidate,1))
    vr=[r for r in plan['domains'][domain]['records']if r['split']=='val'];vk=np.asarray([r['sample_id']+':'+str(i)for r in vr for i in r['retained_original_step_ids']]);vy=np.asarray([x for r in vr for x in r['step_hallucination']]);vc=np.asarray([x for r in vr for x in r['prefix_hallucination']])
    reference = correction_reference(vr)
    for item in candidate:
        leaf=out/f"layer_{item['layer']:02d}";assert sha(leaf/'val.npz')==item['val_prediction_sha256']and sha(leaf/'best.pt')==item['checkpoint_sha256']
        with np.load(leaf/'val.npz',allow_pickle=False)as z:
            assert np.array_equal(z['position_id'],vk)and np.array_equal(z['y'],vy)and np.array_equal(z['c'],vc)
            p=z['probability'];assert np.isfinite(p).all()and np.allclose(p.sum(1),1,rtol=1e-5,atol=2e-6);st=p[:,0];pr=p[:,:2].sum(1)
            auc=[roc_auc_score(vy,st),roc_auc_score(vc,pr)];ap=[average_precision_score(vy,st),average_precision_score(vc,pr)];bce=[log_loss(vy,np.clip(st,1e-15,1-1e-15),labels=[0,1]),log_loss(vc,np.clip(pr,1e-15,1-1e-15),labels=[0,1])]
            actual=dict(mean_AUROC=float(np.mean(auc)),mean_AP=float(np.mean(ap)),mean_BCE=float(np.mean(bce)),step_AUROC=float(auc[0]),prefix_AUROC=float(auc[1]))
            assert all(abs(actual[k]-item['metrics'][k])<1e-9 for k in actual)
            receipt=saved_rho(z['rho'],reference,len(vk))
            assert all(item['val_correction_rho'][k]==v for k,v in receipt.items())
    rank=lambda r:(r['metrics']['mean_AUROC'],r['metrics']['mean_AP'],-r['metrics']['mean_BCE'])
    best=max(candidate,key=rank);assert best['layer']==record['selection']['layer'] and best['epoch']==record['selection']['epoch']
    frozen=rd(out/'FROZEN.json');assert frozen==record['selection'];assert sha(out/f"layer_{best['layer']:02d}"/'best.pt')==best['checkpoint_sha256']
    selected_rho=dict(status='VERIFIED_FROM_SAVED_VAL',layer=best['layer'],epoch=best['epoch'],
                      val_prediction_sha256=best['val_prediction_sha256'],**best['val_correction_rho'])
    with np.load(out/f"layer_{best['layer']:02d}"/'val.npz',allow_pickle=False) as z:
        sc=z['probability'][:,:2].sum(1)
        val_retention=retention_stats(sc,vr)
        prior=np.concatenate([np.maximum.accumulate(np.r_[False,np.asarray(r['prefix_hallucination'][:-1],bool)]) for r in vr])
        val_retention['A_post']=float(roc_auc_score(vc[prior|(vc==1)],sc[prior|(vc==1)]))
    control_rho=previous_selected_rho(domain,vk,vy,vc,reference)
    correction_report=dict(domain=domain,selected_VAL=selected_rho,control_selected_VAL=control_rho,
                           all_candidate_VAL_diagnostics_recomputed=64,additional_model_calls=0)
    receipt_path=out/'SELECTED_VAL_CORRECTION_RHO.json'
    tmp=receipt_path.with_suffix('.pending')
    tmp.write_text(json.dumps(correction_report,indent=2))
    tmp.replace(receipt_path)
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
    result=dict(status='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED',model='qwen3_8_27b',domain=domain,configuration=ARM,metrics=record['metrics'],decomposition=decomposition,selection=best,positions=len(keys),split_seed=43,training_seed=42,split_sha256=sha(HERE/'SPLIT.json'),prediction_sha256=record['prediction_sha256'],source_sha256={f.name:sha(f) for f in HERE.glob('*.py') if f.name!='control.py'},checks=dict(all64_candidates=True,all64_saved_VAL_recomputed=True,global_VAL_selection=True,ids_labels_coverage=True,finite_valid_NUR=True,independent_AUROC_AP=True,TEST_model_replays=0,additional_model_replay_requirement='WAIVED_BY_DIRECT_HUMAN'))
    result.update(val_retention=val_retention,val_correction_rho=selected_rho,control_val_correction_rho=control_rho,
                  selected_val_correction_receipt_sha256=sha(receipt_path))
    result['checks']['all64_saved_VAL_rho_recomputed']=True
    p=out/'INDEPENDENT_ACCEPTANCE.json';p.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':
    for ARM in ('E1','E2','E3'):run(sys.argv[1])
