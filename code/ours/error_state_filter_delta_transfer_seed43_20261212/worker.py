import os, sys, time, json, hashlib
from pathlib import Path
import numpy as np
import torch
from feature_inputs import m, HERE, Inputs
D=['Logic','Factuality','Science']
R=Path('/workspace/qwen_relation/results')/HERE.name
L=Path('/tmp')/HERE.name
L.mkdir(exist_ok=True)

def init():
    m.setup()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    assert m.sha(HERE/'SPLIT.json')==m.rd(HERE/'config.json')['split_sha256']

def cache(d,l):
    init()
    inputs=Inputs(d,l,['train','val'])
    for k,z in inputs.rows.items():
        rec=inputs.data[k]
        assert len(z)==len(rec.records)
        f=L/f'{d}_{k}_{l}.npy'
        x=torch.cat(z).cpu().numpy()
        np.save(f,x)
        assert x.shape==(len(rec.y),5120)
        receipt=dict(sha=m.sha(f),rows=len(x),proof=inputs.proof)
        (R/'reports'/f'{f.stem}.json').write_text(json.dumps(receipt))
        print(f.stem,x.shape,flush=True)

def auc(x,y,h):
    a=np.sort(x[y])
    v=x[~y]
    rank=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    post=h[~y]
    return [float(v*100) for v in [rank.mean(),rank[~post].mean(),rank[post].mean()]]

def metrics(x,d):
    y,c,h=labels[d]
    return [auc(x[:,0],y,h),auc(x[:,1],c,h)]

def prepare(l):
    init()
    parts={}
    ids={'train':set(),'val':set()}
    for k in ids:
        for d in D:
            data=m.Dataset(d,k)
            f=L/f'{d}_{k}_{l}.npy'
            assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
            x=torch.from_numpy(np.load(f)).cuda()
            lens=[len(r['retained_original_step_ids']) for r in data.records]
            ids[k].update(r['canonical_question_id'] for r in data.records)
            assert sum(lens)==len(x)
            y,c=data.y.astype(bool),data.c.astype(bool)
            h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in data.records]).astype(bool)
            if k=='val':labels[d]=y,c,h
            parts[k,d]=x,lens,torch.tensor(np.stack((y,c),axis=1),device='cuda',dtype=torch.float32)
    assert not (ids['train'] & ids['val'])
    return parts

def history(x,lens,rate=.25):
    # Parallel affine scan for causal EMA. Never cross a trajectory boundary.
    prev=torch.arange(len(x),device='cuda')
    start=torch.as_tensor(np.repeat(np.cumsum([0]+lens[:-1]),lens),device='cuda')
    a=rate*x
    j=1
    while j<max(lens):
        a[j:]+=torch.where(((prev[j:]-start[j:])>=j)[:,None],(1-rate)**j*a[:-j],0.)
        j*=2
    return torch.where((prev>start)[:,None],a.roll(1,0),0.)

def features(parts,innovation):
    out={}
    for d in D:
        x=parts['train',d][0]
        sd,mu=torch.std_mean(x,0)
        for k in ['train','val']:
            x,lens,y=parts[k,d]
            z=((x-mu)/sd.clamp_min(1e-5)).clamp(-8,8)
            if innovation:
                h=history(z,lens)
                z=torch.cat([z,z-h,h],1)
            out[k,d]=(z.half(),y)
    return out

def train(data,domain):
    domains=[domain]
    w=torch.zeros((data['train',domains[0]][0].shape[1],2),device='cuda',requires_grad=True)
    b=torch.zeros(2,device='cuda',requires_grad=True)
    optimizer=torch.optim.Adam([w,b],lr=.0003,weight_decay=.01)
    gen=torch.Generator(device='cuda').manual_seed(42)
    saved={}
    for epoch in range(1,17):
        order=[(d,ix) for d in domains for ix in torch.randperm(len(data['train',d][1]),device='cuda',generator=gen).split(1024)]
        np.random.default_rng(42+epoch).shuffle(order)
        for d,ix in order:
            x,y=data['train',d]
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(x.index_select(0,ix).float()@w+b,y.index_select(0,ix))
            loss.backward()
            optimizer.step()
        if epoch in (1,2,4,8,16):
            with torch.no_grad():
                saved[epoch]={d:(data['val',d][0].float()@w+b).cpu().numpy() for d in domains}
    return saved

labels={}
def run(l):
    parts=prepare(l)
    x=torch.randn(12,5,device='cuda')
    h=history(x,[3,1,8])
    for j in range(12):
        if j in (0,3,4):mem=torch.zeros_like(x[j])
        torch.testing.assert_close(h[j],mem)
        mem=.75*mem+.25*x[j]
    results={}
    for innovation in (False,True):
        data=features(parts,innovation)
        for d in D:print('TRAIN',d,len(data['train',d][1]),flush=True)
        for d in D:
            local=train(data,d)
            for e in local:
                for mix in (0,):
                    key=f'innovation={innovation},epoch={e},shared={mix}'
                    x=local[e][d]
                    assert np.isfinite(x).all()
                    results.setdefault(key,{})[d]=metrics(x,d)
        del data
        (R/'grid.json').write_text(json.dumps(results))
        print('DONE',innovation,torch.cuda.max_memory_reserved(),flush=True)
    (R/'COMPLETE').touch()

if __name__=='__main__':
    if sys.argv[1]=='cache':cache(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='run':run(int(sys.argv[2]))
