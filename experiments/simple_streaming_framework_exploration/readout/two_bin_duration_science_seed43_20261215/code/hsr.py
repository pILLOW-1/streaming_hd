"""Fit current-step event heads on whole retained trajectories with marginal BCE."""
import fcntl
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from retained_history import scores
from feature_inputs import BASE, HERE, Inputs, m
from state_model import StateModel, marginal_bce

ROOT = HERE.parent
ARM = 'E3'
BATCH = 256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.pending')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def snap(path, **values):
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def batches(records, order, start=0):
    cursor = start
    while cursor < len(order):
        begin = cursor
        retained = 0
        while cursor < len(order) and retained < BATCH:
            retained += len(records[order[cursor]]['retained_original_step_ids'])
            cursor += 1
        yield order[begin:cursor], cursor


def probability_array(marginals):
    q, p = np.asarray(marginals, dtype=np.float64).T
    assert np.all(np.isfinite(marginals)) and np.all((0 <= q) & (q <= p + 2e-6) & (p <= 1+2e-6))
    p = np.clip(p, q, 1.)
    return np.column_stack((q, p - q, 1. - p))


@torch.inference_mode()
def predict(net, inputs, part):
    net.eval()
    data = inputs.data[part]
    order = list(range(len(data.records)))
    chunks = []
    for ids, _ in batches(data.records, order):
        rows=[inputs.rows[part][i] for i in ids]
        events=net.forward_batch_events(torch.cat(rows),list(map(len,rows)),teacher=None if ARM=='E3' else torch.cat([inputs.va[i] for i in ids]))
        chunks.append(events.cpu().numpy())
    values = np.concatenate(chunks)
    return probability_array(values[:, :2]), values[:, 2], values[:, 3]


def correction_positions(records):
    """Select an immediately preceding *original* step with an observed positive Prefix."""
    parts = []
    for row in records:
        ids = np.asarray(row['retained_original_step_ids'])
        prefix = np.asarray(row['prefix_hallucination'])
        step = np.asarray(row['step_hallucination'])
        assert len(ids) == len(prefix) == len(step) and len(ids) > 0 and (np.diff(ids) > 0).all()
        mask = np.zeros(len(ids), dtype=bool)
        mask[1:] = (prefix[:-1] == 1) & (step[1:] == 0)
        parts.append(mask)
    return np.concatenate(parts)


def val_correction_rho(rho, prefix, eligible):
    assert rho.shape == prefix.shape == eligible.shape
    assert np.isfinite(rho).all() and ((0 <= rho) & (rho <= 1)).all()
    corrected = (prefix[eligible] == 0)
    n = int(corrected.sum())
    rest = int(len(corrected) - n)
    auc = float(roc_auc_score(corrected, rho[eligible])) if n and rest else None
    return dict(AUROC=auc, n_correction=n, n_continuation=rest, positive='current Prefix=0',
                eligibility='preceding retained step has known Prefix=1 and current Step=0')


def gate():

    from test_retained_history import check_forward_and_gradients
    m.setup()
    check_forward_and_gradients('cuda')
    sizes = [80,120,100,301,2]
    records = [dict(retained_original_step_ids=list(range(n))) for n in sizes]
    groups = list(batches(records, list(range(5))))
    assert [g for g,_ in groups] == [[0,1,2], [3], [4]]
    assert list(batches(records,list(range(5)),groups[0][1])) == groups[1:]
    fixture = [dict(retained_original_step_ids=[0,2,3,4,5], step_hallucination=[1,0,0,1,0],prefix_hallucination=[1,1,0,1,1]),
               dict(retained_original_step_ids=[1], step_hallucination=[0],prefix_hallucination=[0])]
    mask = correction_positions(fixture)
    assert mask.tolist() == [False,False,True,False,True,False]
    diag = val_correction_rho(np.array([0.,0.,.9,0.,.1,0.]),np.array([1,1,0,1,1,0]),mask)
    assert diag['AUROC'] == 1.0 and diag['n_correction'] == diag['n_continuation'] == 1
    parameter_count = sum(p.numel() for p in StateModel(5120).parameters())
    assert parameter_count == 3 * (5120 + 1) + 2
    write(ROOT/'reports/MODEL_BATCH_GATE.json', dict(status='PASS', grouped_forward_gradient_equal=True,
          whole_trajectory_overflow=True, retained_only_supervision=True, retained_only_history=True,
          parameter_count=parameter_count))


def fit(domain, layer,inputs):
    m.setup()
    leaf = ROOT/domain/ARM/f'layer_{layer:02d}'
    leaf.mkdir(parents=True, exist_ok=True)
    with (leaf/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (leaf/'DONE.json').exists():
            return
        deadline = float(m.rd(ROOT/'BUDGET.json')['deadline'])-45.
        if time.time() >= deadline or (ROOT/'STOP').exists():
            return
        entered = time.time()

        train, val = inputs.data['train'], inputs.data['val']
        correction_mask = correction_positions(val.records)
        assert not set(train.group) & set(val.group)
        source_files = ['worker.py','feature_inputs.py','retained_history.py','state_model.py','direct_io.py',
                        'source_cache.py','config.json','SPLIT.json']
        pins = {'files': {name:m.sha(HERE/name) for name in source_files},
                'sources': inputs.proof,
                'pooling':m.sha(BASE/'a2_original/pooling.py'), 'batch_target':BATCH}
        write(leaf/'INPUT_PINS.json', pins)
        print('FIT_READY', domain, layer, 'load_seconds', time.time()-entered, flush=True)
        net = StateModel(5120).cuda()
        opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=m.rd(HERE/'config.json')['weight_decay'])
        rng = np.random.default_rng(42)
        path = leaf/'resume.pt'
        epoch, nextpos, loss_sum, seen, best, order = 1, 0, 0., 0, None, None
        def save():
            m.atomic_torch(path, dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                next_position=nextpos, order=order, loss_sum=loss_sum, seen=seen, best=best, pins=pins,
                order_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
        if path.exists():
            state = torch.load(path,map_location='cpu',weights_only=False)
            assert state['pins'] == pins
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            epoch,nextpos,order,loss_sum,seen,best = (state[k] for k in ('epoch','next_position','order','loss_sum','seen','best'))
            rng.bit_generator.state = state['order_rng']
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        else:
            save()
        yl = torch.as_tensor(train.y,device='cuda',dtype=torch.float)
        cl = torch.as_tensor(train.c,device='cuda',dtype=torch.float)
        from state_model import prior_log_age
        ends = np.r_[0,np.cumsum([len(r['retained_original_step_ids']) for r in train.records])]
        last_save = time.time()
        stop_file = ROOT/'STOP'
        last_stop_check = 0.
        ages=None if ARM in ['E0','E3'] else adapt(torch.as_tensor(np.concatenate([prior_log_age(train.c[i:j]) for i,j in zip(ends,ends[1:])]),device='cuda'))
        while epoch <= 100:
            started = time.time()
            if order is None:
                order = rng.permutation(len(train.records)).tolist()
            net.train()
            for ids, end in batches(train.records, order, nextpos):
                now = time.time()
                stop_flag = False
                if now - last_stop_check >= 2:
                    stop_flag = stop_file.exists()
                    last_stop_check = now
                if now >= deadline or stop_flag:
                    save()
                    return
                opt.zero_grad(set_to_none=True)
                ix = torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids]),device='cuda')
                rows=[inputs.rows['train'][i] for i in ids]
                pred=net.forward_batch_events(torch.cat(rows),[len(row) for row in rows],teacher=None if ARM=='E3' else (ages[ix] if ARM!='E0' else yl.new_zeros((len(ix),2))))
                loss = marginal_bce(pred[:, :2], yl[ix], cl[ix])
                loss.backward()
                value = float(loss.detach())
                if not np.isfinite(value):
                    raise FloatingPointError('Invalid loss; last finite checkpoint preserved')
                opt.step()
                nextpos = end
                seen += len(ix)
                loss_sum += value * len(ix)
                if now-last_save > 30.:
                    save()
                    last_save = now
            assert seen == len(train.y)
            probabilities, rho, eta = predict(net, inputs, 'val')
            stats = m.a2.val_stats(val, probabilities)
            if best is None or m.a2.rank(stats) > m.a2.rank(best['metrics']):
                best = dict(duration=net.duration.detach().cpu().tolist(),domain=domain,arm=ARM,layer=layer,epoch=epoch,metrics=stats,
                            val_correction_rho=val_correction_rho(rho,val.c,correction_mask))
                m.atomic_torch(leaf/'best.pt', {k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                snap(leaf/'val.npz', probability=probabilities,rho=rho,eta=eta,position_id=val.keys,y=val.y,c=val.c)
            with (leaf/'curve.jsonl').open('a') as stream:
                print(json.dumps(dict(epoch=epoch,loss=loss_sum/seen,stats=stats)),file=stream)
            if epoch in [3,25,50,100]:
                snap(leaf/f'val_{epoch}.npz',probability=probabilities,rho=rho,eta=eta,position_id=val.keys,y=val.y,c=val.c)
            write(leaf/'PROGRESS.json',dict(epoch=epoch,metrics=stats,train_position_weighted_batch_loss=loss_sum/seen,
                  seconds=time.time()-started,host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  gpu_peak=torch.cuda.max_memory_reserved(),time=time.time()))
            print(domain,ARM,epoch,best['epoch'],flush=True)
            epoch, nextpos, order, seen, loss_sum = epoch+1, 0, None, 0, 0.
            if epoch%5==1:save()
            last_save = time.time()
        write(leaf/'DONE.json',dict(best,trained_epochs=epoch-1,checkpoint_sha256=m.sha(leaf/'best.pt'),
                                      val_prediction_sha256=m.sha(leaf/'val.npz')))



from state_model import prior_log_age
def adapt(z):
    if ARM=='E1':return (z>0).float()
    return z.clamp(max=float(np.log(3))) if ARM=='E2' else z
def check(leaf,data,ep=None):
    f=np.load(leaf/('val.npz' if ep is None else f'val_{ep}.npz'))
    ids,y,c=f['position_id'],f['y'].astype(int),f['c'].astype(int)
    assert np.array_equal(ids,data.keys) and len(set(ids))==len(ids) and np.array_equal(y,data.y) and np.array_equal(c,data.c)
    q=f['probability'][:,0];p=q+f['probability'][:,1];r=f['rho'];e=f['eta']
    u=[];g=[];i=0;states=[];targets=[]
    for row in data.records:
        a=b=0.;prev=False;seen=False
        for j in row['retained_original_step_ids']:
            assert str(ids[i])==str(row['sample_id'])+':'+str(j)
            g.append(1 if prev else 2 if seen else 0)
            un=q[i]*(1-a)+(1-q[i])*b*e[i];us=a*(1-(1-q[i])*r[i])
            rn=(1-q[i])*a*r[i];rs=(1-q[i])*b*(1-e[i])
            states.append([un,us,rn,rs])
            targets.append([c[i] and not prev,c[i] and prev,not c[i] and prev,not c[i] and not prev and seen])
            a,b=q[i]+(1-q[i])*(a*(1-r[i])+b*e[i]),(1-q[i])*(a*r[i]+b*(1-e[i]))
            assert abs(un+us-a)+abs(rn+rs-b)<1e-6
            u.append(a);prev=bool(c[i]);seen |= prev;i+=1
    assert i==len(ids) and max(abs(p-u))<.0002
    g=np.array(g)
    def auc(y,s):
        a=np.sort(s[y==1]);b=s[y==0]
        z=1-(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/(2*len(a))
        assert abs(z-roc_auc_score(y,s))<1e-8
        return 100*z
    mask=(g==1)&(y==0);mr=(g==2)&(y==0)
    res=m.rd(leaf/'DONE.json')
    if ep is None:assert m.sha(leaf/'val.npz')==res['val_prediction_sha256']
    else:res=dict(epoch=ep)
    if ARM=='E3':
        res['state_auc']=[auc(x,v) for x,v in zip(np.array(targets,int).T,np.array(states).T)]
        res['conditional_age_auc']=[]
        for x in [0,2]:
            tar=np.array(targets,int);keep=tar[:,x:x+2].sum(1)>0
            s=np.array(states)[keep,x:x+2]
            res['conditional_age_auc'].append(auc(tar[keep,x],s[:,0]/np.maximum(s.sum(1),1e-15)))
    res.update(step=auc(y,q),prefix=auc(c,p),rho=auc(1-c[mask],r[mask]),eta=auc(c[mr],e[mr]),n=len(ids),nU=int(mask.sum()),nR=int(mr.sum()))
    for key,h in [('pre',(g==0)|(c==1)),('post',(g!=0)|(c==1))]:res[key]=auc(c[h],p[h])
    return res
if __name__=='__main__':
    domain=sys.argv[1]
    domain_lock=(ROOT/(domain+'.lock')).open('a')
    fcntl.flock(domain_lock,fcntl.LOCK_EX)
    if (ROOT/domain/'result.json').exists():sys.exit(0)
    layer=m.rd(HERE/'config.json')['layers'][domain]
    m.setup()
    from state_model import verify
    verify()
    inputs=Inputs(domain,layer,['train','val'])
    data=inputs.data['val'];res={}
    for ARM in ['E0','E3','E2','E1','E4']:
        inputs.va=[torch.zeros((len(r['retained_original_step_ids']),2),device='cuda') for r in data.records] if ARM in ['E0','E3'] else [adapt(torch.tensor(prior_log_age(row['prefix_hallucination']),device='cuda')) for row in data.records]
        fit(domain,layer,inputs)
        leaf=ROOT/domain/ARM/f'layer_{layer:02d}'
        res[ARM]=check(leaf,data)
        res[ARM]['fixed']=[check(leaf,data,i) for i in [3,25,50,100]]
        write(ROOT/domain/'partial.json',res)
    write(ROOT/domain/'result.json',dict(domain=domain,results=res))
