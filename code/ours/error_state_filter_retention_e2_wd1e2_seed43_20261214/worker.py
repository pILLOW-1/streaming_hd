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

ROOT = Path('/workspace/qwen_relation/results') / HERE.name
ARM = 'RetentionE2WD1e2'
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
        events = scores(net, inputs.rows[part], ids)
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
        mask[1:] = (np.diff(ids) == 1) & (prefix[:-1] == 1) & (step[1:] == 0)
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
                eligibility='immediately preceding original step has known Prefix=1 and current Step=0')



def segment_targets(labels, lengths, device):
    """Only TRAIN. For each eligible run its non-initial rows have total weight one."""
    import numpy as np
    y = np.asarray(labels).reshape(-1)
    assert sum(lengths) == len(y) and min(lengths) > 0 and np.isin(y, [0,1]).all()
    reset = np.r_[True, y[1:] != y[:-1]]
    reset[np.cumsum(lengths)[:-1]] = True
    start = np.flatnonzero(reset)
    size = np.diff(np.r_[start,len(y)])
    initial = np.zeros(len(y), dtype=bool)
    initial[np.r_[0,np.cumsum(lengths)[:-1]]] = True
    eligible = (size > 1) & ((y[start] == 1) | ~initial[start])
    weights = np.repeat(eligible.astype(float)/np.maximum(1,size-1),size)
    weights[start] = 0.
    return torch.as_tensor(reset,device=device),torch.as_tensor(weights,device=device,dtype=torch.float64)


def retention(p, y, reset, weight):
    """Previous peak is a detached target. Offsets make each new run dominate earlier runs."""
    confidence = torch.where(y.bool(), p, 1.-p)
    with torch.no_grad():
        shift = reset.cumsum(0).double()*2.
        history = (confidence.double()+shift).cummax(0).values-shift
        target = torch.roll(history, 1).to(p.dtype)
    return ((target-confidence).relu().square()*weight).sum().div(weight.sum().clamp_min(1.)).to(p.dtype)


def verify_retention(device):
    # Two trajectories touch with the same label. Include clean, recovered and singleton runs.
    y = torch.tensor([0,0,1,1,1,0,0,0,1,1,1,0,0],device=device,dtype=torch.float32)
    p = torch.tensor([.2,.7,.9,.75,.55,.2,.15,.4,.9,.2,.1,.6,.8],device=device,requires_grad=True)
    reset,w = segment_targets(y.cpu().numpy(),[9,4],device)
    loss = retention(p,y,reset,w)
    expected = ((.15**2+.35**2)/2+.25**2/2+.1**2+.2**2)/4
    assert abs(float(loss)-expected)<1e-6
    gradient = torch.autograd.grad(loss,p)[0]
    expected_grad = torch.tensor([0,0,0,-.15/4,-.35/4,0,0,.25/4,0,0,-.05,0,.1],device=device)
    torch.testing.assert_close(gradient,expected_grad,atol=1e-6,rtol=1e-6)
    assert retention(p[:3],y[:3],*segment_targets([0,0,1],[3],device)).item()==0
    net=StateModel(4).to(device)
    pred=net.forward_batch_events(torch.randn(len(p),4,device=device),[9,4])
    retention(pred[:,1],y,reset,w).backward()
    assert net.step.weight.grad is None or not net.step.weight.grad.any()

def gate():
    verify_retention("cuda")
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
    assert parameter_count == 3 * (5120 + 1)
    write(ROOT/'reports/MODEL_BATCH_GATE.json', dict(status='PASS', grouped_forward_gradient_equal=True,
          whole_trajectory_overflow=True, retained_only_supervision=True, retained_only_history=True,
          parameter_count=parameter_count))


def fit(domain, layer):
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
        inputs = Inputs(domain, layer, ['train','val'])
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
        ends = np.r_[0,np.cumsum([len(r['retained_original_step_ids']) for r in train.records])]
        reset,weight=segment_targets(train.c,np.diff(ends),'cuda')
        last_save = time.time()
        stop_file = ROOT/'STOP'
        last_stop_check = 0.
        while epoch <= 100 and (best is None or epoch - 1 - best['epoch'] < 10):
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
                pred = scores(net, inputs.rows['train'], ids)
                ix = torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1]) for i in ids]),device='cuda')
                loss = marginal_bce(pred[:, :2], yl[ix], cl[ix])
                loss = loss + retention(pred[:,1],cl[ix],reset[ix],weight[ix])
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
                best = dict(domain=domain,arm=ARM,layer=layer,epoch=epoch,metrics=stats,
                            val_correction_rho=val_correction_rho(rho,val.c,correction_mask))
                m.atomic_torch(leaf/'best.pt', {k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                snap(leaf/'val.npz', probability=probabilities,rho=rho,eta=eta,position_id=val.keys,y=val.y,c=val.c)
            write(leaf/'PROGRESS.json',dict(epoch=epoch,metrics=stats,train_position_weighted_batch_loss=loss_sum/seen,
                  seconds=time.time()-started,host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  gpu_peak=torch.cuda.max_memory_reserved(),time=time.time()))
            print('EPOCH',domain,layer,epoch,stats,flush=True)
            epoch, nextpos, order, seen, loss_sum = epoch+1, 0, None, 0, 0.
            save()
            last_save = time.time()
        write(leaf/'DONE.json',dict(best,trained_epochs=epoch-1,checkpoint_sha256=m.sha(leaf/'best.pt'),
                                      val_prediction_sha256=m.sha(leaf/'val.npz')))


def finalize(domain):
    m.setup()
    out = ROOT/domain/ARM
    with (out/'.test.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'TEST_COMPLETE.json').exists():
            return
        selected = max((m.rd(out/f'layer_{l:02d}/DONE.json') for l in range(1,65)), key=lambda r:m.a2.rank(r['metrics']))
        leaf = out/f"layer_{selected['layer']:02d}"
        assert m.sha(leaf/'best.pt') == selected['checkpoint_sha256'] and m.sha(leaf/'val.npz') == selected['val_prediction_sha256']
        frozen = out/'FROZEN.json'
        if frozen.exists():
            assert m.rd(frozen) == selected
        else:
            write(frozen,selected)
        with np.load(leaf/'val.npz',allow_pickle=False) as v:
            pv = v['probability']
            thresholds = [m.stream.select_threshold(v['y'],pv[:,0]),m.stream.select_threshold(v['c'],pv[:,:2].sum(1))]
        test_path = out/'test.npz'
        if not test_path.exists():
            assert not (out/'TEST_STARTED.json').exists(), 'Frozen TEST already started without complete saved predictions'
            inputs = Inputs(domain,selected['layer'],['test'])
            test = inputs.data['test']
            net = StateModel(5120).cuda()
            net.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True))
            write(out/'TEST_STARTED.json',dict(selection=selected,time=time.time()))
            p, rho, eta = predict(net,inputs,'test')
            snap(test_path,rho=rho,eta=eta,position_id=test.keys,y=test.y,c=test.c,step=p[:,0],prefix=p[:,:2].sum(1),probability=p)
        with np.load(test_path,allow_pickle=False) as v:
            metrics = {}
            for i,(name,target) in enumerate((('step','y'),('prefix','c'))):
                y, score = v[target], v[name]
                metrics[name] = m.stream.evaluate_metrics(y,score,thresholds[i])
                metrics[name]['BCE'] = float(log_loss(y,np.clip(score,1e-15,1-1e-15),labels=[0,1]))
        write(out/'TEST_COMPLETE.json',dict(status='FROZEN_TEST_SAVED_PENDING_INDEPENDENT_ACCEPTANCE',
              metrics=metrics,selection=selected,prediction_sha256=m.sha(test_path)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gate':
        gate()
    elif cmd == 'science-cache':
        import source_cache
        # Keep the new receipt under this experiment when rebuilding node-local headers.
        (ROOT/'control').mkdir(parents=True, exist_ok=True)
        source_cache.ROOT = ROOT
        source_cache.build(int(sys.argv[2]))
    elif cmd == 'fit':
        fit(sys.argv[2],int(sys.argv[3]))
    elif cmd == 'finalize':
        finalize(sys.argv[2])
    else:
        raise ValueError(f'Unknown action {cmd!r}')
