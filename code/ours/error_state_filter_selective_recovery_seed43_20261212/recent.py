import hashlib
import json
import sys
from pathlib import Path

import numpy as np

source = 'error_state_filter_current_step_wd1e2_seed43_20261209'
run = Path('/workspace/qwen_relation/results/error_state_filter_selective_recovery_seed43_20261212')
plan = Path('/workspace/streaming_hd/ours') / source / 'SPLIT.json'
val_pins = {"Factuality": [47, "57d8150c99433d724ebc4477e6a1d50c23a96a6b2c83cfb5e3fd65591613c566", "fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124"], "Logic": [48, "3b5f98a53401ca1677813a3ea73b31b3d1376f11a8e5b8759b3318cffe595734", "fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124"], "Science": [47, "b9b466b6a014d9b83270a4e395e2c7f6bf5d784417a4abcc57459dfd64b9cc45", "fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124"]}
test_pins = {"Factuality": "d88cd765f2c17cd4df14bebb38e853fcba9cea50ec73aa14cca321c6a983a053", "Logic": "5eb03e45deaeecf042cb51ba8c7ee7505fa41c5111d4698f4d181f45e9dc16fc", "Science": "4f133c43c090bb596169d8086436f324dbeb8895815d70fe68d4d20677dc8f8d"}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(domain, split):
    layer, digest, plan_hash = val_pins[domain]
    folder = run.parent / source / domain / 'CurrentStepFilterWD1e2'
    assert sha(plan) == plan_hash
    path = folder / f'layer_{layer:02d}/val.npz'
    if split == 'test':
        path = folder / 'test.npz'
        digest = test_pins[domain]
    assert sha(path) == digest
    rows = [row for row in json.loads(plan.read_text())['domains'][domain]['records']
            if row['split'] == split]
    keys = [row['sample_id'] + ':' + str(i) for row in rows for i in row['retained_original_step_ids']]
    starts = np.zeros(len(keys), dtype=bool)
    history = np.zeros_like(starts)
    offset = 0
    for row in rows:
        labels = row['prefix_hallucination']
        starts[offset] = True
        history[offset+1:offset+len(labels)] = np.maximum.accumulate(labels[:-1])
        offset += len(labels)
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data['position_id'], keys) and len(set(keys)) == len(keys)
        for key,field in [('y','step_hallucination'), ('c','prefix_hallucination')]:
            assert np.array_equal(data[key], [v for row in rows for v in row[field]])
        q = data['probability'][:, 0]
        p = data['probability'][:, :2].sum(1)
        assert np.all((0 <= q) & (q <= p) & (p <= 1+1e-7))
        return q, p, starts, history, data['y'].astype(bool), data['c'].astype(bool)


def adjust(q,p,starts,item):
    if not item['a']:
        return p
    ref=np.empty(len(q))
    peak=0.
    for i,x in enumerate(p if item['kind']=='p' else q):
        if starts[i]:
            peak=0.
        ref[i]=peak
        peak=max(x,item['decay']*peak)
    denom=(1.-q.astype(float))*ref
    retention=np.divide(p-q,denom,out=np.ones_like(ref),where=denom>0).clip(0,1)
    return q+(p-q)*retention**item['a']


def metrics(scores, positive, history, check=False):
    def auc(negative):
        pos = scores[positive]
        neg = np.sort(scores[negative])
        value = (neg.searchsorted(pos, 'left') + neg.searchsorted(pos, 'right')).mean() / (2*len(neg))
        if check:
            take = positive | negative
            _, indices, freq = np.unique(scores[take], return_inverse=True, return_counts=True)
            ranks = (np.cumsum(freq) - (freq-1)/2)[indices]
            independent = (ranks[positive[take]].mean() - (len(pos)+1)/2) / len(neg)
            assert abs(value-independent) < 1e-10
        return float(value)
    return dict(auc=auc(~positive), pre=auc(~positive & ~history), post=auc(~positive & history))


def select():
    records=[dict(kind='control',a=0,domains={})]+[dict(kind=k,decay=h,a=a,domains={}) for k in ('p','q') for h in (0,.8,.95,1.) for a in (.125,.25,.5,1.,2.)]
    for domain in val_pins:
        q,p,starts,history,y,c=load(domain,'val')
        for item in records:
            item['domains'][domain]=metrics(adjust(q,p,starts,item),c,history)
    def eligible(item):
        gains=[item['domains'][d]['auc']-records[0]['domains'][d]['auc'] for d in val_pins]
        return item is records[0] or (sum(gains)>0 and min(gains)>=-.0025 and all(item['domains'][d]['post']>records[0]['domains'][d]['post'] for d in val_pins))
    best = max(filter(eligible,records),key=lambda item:sum(v['post'] for v in item['domains'].values()))
    run.mkdir(exist_ok=True)
    with (run/'selection.json').open('x') as f:
        json.dump(dict(best=best,grid=records),f)
    print(json.dumps(dict(base=records[0],best=best,count=sum(map(eligible,records))-1,top=max(records,key=lambda i:sum(x['post'] for x in i['domains'].values())),sha=sha(run/'selection.json'))))


def evaluate(pin):
    assert sha(run/'selection.json') == pin
    best = json.loads((run/'selection.json').read_text())['best']
    assert best['a'] > 0
    with (run/'TEST_STARTED').open('x') as f:
        f.write(pin)
    results = {}
    for domain in val_pins:
        q,p,starts,history,y,c = load(domain,'test')
        corrected = adjust(q,p,starts,best)
        assert np.all((q <= corrected) & (corrected <= p+1e-12))
        path = run / (domain+'.npz')
        np.savez_compressed(path, prefix=corrected)
        with np.load(path) as saved:
            results[domain] = dict(step=metrics(q,y,history,True),base=metrics(p,c,history,True),
                                   prefix=metrics(saved['prefix'],c,history,True),sha=sha(path),n=len(c))
    with (run/'result.json').open('x') as f:
        json.dump(results,f)
    print(json.dumps(results))


if __name__ == '__main__':
    if sys.argv[1] == 'val':
        select()
    elif sys.argv[1] == 'test':
        evaluate(sys.argv[2])
