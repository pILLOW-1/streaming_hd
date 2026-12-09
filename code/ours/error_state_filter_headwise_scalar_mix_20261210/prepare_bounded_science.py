"""Build the retained-step FP32 feature bank on the pod's disposable local disk."""
import concurrent.futures
import multiprocessing
from functools import lru_cache
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from feature_inputs import HERE, BASE, m, original_pools, pools, select_retained

ROOT = Path('/workspace/qwen_relation/results') / HERE.name
LOCAL = Path('/tmp') / HERE.name
PARTS = ('train', 'val', 'test')

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.pending')
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)

def layout(domain):
    data = {p: m.Dataset(domain,p) for p in PARTS}
    rows, spans = [], {}
    start = 0
    for part in PARTS:
        for row in data[part].records:
            sid = row['sample_id']
            assert sid not in spans
            ids = row['retained_original_step_ids']
            assert ids and all(a < b for a,b in zip(ids,ids[1:]))
            end = start + len(ids)
            spans[sid] = (start,end)
            rows.append(row)
            start = end
    return data, rows, spans, start

@lru_cache(maxsize=4096)
def exp_weight(length):
    weight = torch.exp(3*torch.linspace(0, 1, length, dtype=torch.float32))
    return (weight / weight.sum())[:, None]

def fast_pool(visible, spans, origin):
    out = np.empty((len(spans), visible.shape[1]), np.float32)
    for i,(a,b) in enumerate(spans):
        assert 0 <= a-origin < b-origin <= len(visible)
        bag = torch.from_numpy(visible[a-origin:b-origin])
        out[i] = (bag * exp_weight(b-a)).sum(0).numpy()
    return out

def step_groups(spans,origin,width):
    groups=[]
    start=0
    for j,(a,b) in enumerate(spans):
        assert a>=origin and b>a and (j==0 or a>=spans[j-1][1])
        if j>start and (b-spans[start][0])*width*2>32*2**20:
            groups.append((start,spans[start:j]))
            start=j
    groups.append((start,spans[start:]))
    return [(j,[(a-origin,b-origin) for a,b in group]) for j,group in groups]

def pool_one_layer(stream,offset,width,groups,steps):
    out=np.empty((steps,width),np.float32)
    for j,group in groups:
        a,b=group[0][0],group[-1][1]
        stream.seek(offset+a*width*2)
        count=(b-a)*width
        packed=np.fromfile(stream,dtype='<u2',count=count)
        assert packed.size==count
        visible=(packed.astype(np.uint32)<<16).view(np.float32).reshape(b-a,width)
        out[j:j+len(group)]=fast_pool(visible,group,a)
    return out

def consume_pair(pair):
    # A process has its own Python interpreter and weight cache.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as threads:
        list(threads.map(_produce, pair))
    return len(pair)

def build(domain, slot):
    global _produce
    from direct_io import read_visible
    import source_cache as sc
    torch.set_num_threads(1)
    assert m.sha(HERE/'SPLIT.json') == m.rd(HERE/'config.json')['split_sha256']
    home = LOCAL / domain
    home.mkdir(parents=True,exist_ok=True)
    data, rows, spans, n = layout(domain)
    ntrain = len(data['train'].y)
    path = home/'bank.f32'
    if not path.exists():
        needed = n*64*5120*4
        free = shutil.disk_usage(home).free
        if free < needed+2*2**30:
            raise OSError(f'Local storage: need {needed} bytes, free {free}')
        with path.open('xb') as f:
            os.posix_fallocate(f.fileno(),0,needed)
    assert path.stat().st_size == n*64*5120*4
    bank = np.memmap(path,dtype='float32',mode='r+',shape=(n,64,5120))
    if (home/'ready.json').exists():
        return
    def moments(x):
        return [x.sum(dtype=np.float64), np.einsum('ij,ij->',x,x,dtype=np.float64)]
    workers = 24 if domain=='Science' else 4
    if domain=='Science':
        sc.build(slot)
        manifest=sc.BASE/'SCIENCE_MANIFEST.json'
        cached=sc.get_cache(m.sha(manifest))
        pins={r['sample_id']:r for r in m.rd(manifest)['files']}
        root=Path(m.rd(sc.BASE/'COPY_CLOSEOUT.json')['destination'])
        def produce(item):
            i,row=item
            mark=home/f'row_{i}.json'
            if mark.exists():return
            sid=row['sample_id'];p=pins[sid];file=root/p['relative_path']
            st=file.stat();verified=cached[sid]['verified']
            assert verified['signature'][:3]==[st.st_size,st.st_mtime_ns,st.st_ino]
            assert verified['SHA256']==p['SHA256'] and p['native_input_SHA256']==row['native_input_SHA256']
            s=select_retained(row['all_spans'],row['retained_original_step_ids'])
            origin=row['origin'];a,b=spans[sid]
            stats=[]
            width=p['shape'][2]
            assert width==5120 and p['shape'][0]==64
            stride=p['shape'][1]*width*2
            groups=step_groups(s,origin,width)
            with file.open('rb',buffering=0) as stream:
                for layer in range(64):
                    x=pool_one_layer(stream,cached[sid]['data_offset']+layer*stride,width,groups,b-a)
                    assert np.isfinite(x).all()
                    bank[a:b,layer]=x
                    if a<ntrain:
                        stats.append(moments(x))
            write(mark,dict(index=i,sid=sid,stats=stats))
        jobs=list(enumerate(rows))
    else:
        wanted={r['sample_id']:r for r in rows}
        def produce(layer):
            mark=home/f'layer_{layer}.json'
            if mark.exists():return
            stats=np.zeros(2);seen=set()
            def put(sid,ids,x):
                assert sid not in seen and ids==wanted[sid]['retained_original_step_ids']
                a,b=spans[sid]
                assert x.shape==(b-a,5120) and np.isfinite(x).all()
                bank[a:b,layer-1]=x
                if a<ntrain:stats[:]+=moments(x)
                seen.add(sid)
            proof=original_pools(domain,layer,wanted,put)
            assert seen==set(wanted)
            write(mark,dict(layer=layer,stats=stats.tolist(),proof=proof))
        jobs=list(range(1,65))
    assert domain == 'Science'
    _produce = produce
    pending = [item for item in jobs if not (home/f'row_{item[0]}.json').is_file()]
    # Large trajectories first within each split, keeping TRAIN and VAL first.
    part_rank={row['sample_id']:i for i,part in enumerate(PARTS) for row in data[part].records}
    pending.sort(key=lambda item: (part_rank[item[1]['sample_id']],
                                   -pins[item[1]['sample_id']]['shape'][1]))
    groups = [pending[i:i+2] for i in range(0,len(pending),2)]
    done = len(jobs)-len(pending)
    ctx = multiprocessing.get_context('fork')
    with ctx.Pool(12) as pool:
        for count in pool.imap_unordered(consume_pair,groups,chunksize=1):
            done += count
            write(ROOT/domain/'PREP.json',dict(done=done,total=len(jobs),time=time.time(),units='trajectories'))
    assert done == len(jobs)
    bank.flush()
    if domain=='Science':
        stats=np.sum([m.rd(home/f'row_{i}.json')['stats'] for i,r in jobs if spans[r['sample_id']][0]<ntrain],axis=0)
    else:
        stats=np.array([m.rd(home/f'layer_{l}.json')['stats'] for l in jobs])
    mean,second=(stats/(ntrain*5120)).T
    sigma=np.sqrt(second-mean**2)
    assert mean.shape==(64,) and np.isfinite(sigma).all() and (sigma>0).all()
    proof=dict(domain=domain,shape=list(bank.shape),train_positions=ntrain,mean=mean.tolist(),std=sigma.tolist(),
               split_sha256=m.sha(HERE/'SPLIT.json'),pool_sha256=m.sha(BASE/'a2_original/pooling.py'))
    write(home/'ready.json',proof)
    write(ROOT/domain/'BANK.json',proof)

def io_gate():
    import source_cache as sc
    from direct_io import read_visible
    mf=sc.BASE/'SCIENCE_MANIFEST.json'
    verified=sc.get_cache(m.sha(mf))
    root=Path(m.rd(sc.BASE/'COPY_CLOSEOUT.json')['destination'])
    pins=m.rd(mf)['files']
    for pin in (pins[0],pins[len(pins)//2],pins[-1]):
        file=root/pin['relative_path']
        offset=verified[pin['sample_id']]['data_offset']
        for layer in (1,32,64):
            length=min(64,pin['shape'][1])
            reference=read_visible(file,offset,pin['shape'],layer,length)
            with file.open('rb',buffering=0) as f:
                f.seek(offset+(layer-1)*pin['shape'][1]*5120*2)
                block=np.fromfile(f,dtype='<u2',count=length*5120)
            candidate=(block.astype(np.uint32)<<16).view(np.float32).reshape(length,5120)
            assert np.array_equal(candidate,reference)
            spans=[(0,1),(1,12),(18,length)] if length>20 else [(0,length)]
            expected=pools(reference,spans,0,('step_exp',))['step_exp']
            with file.open('rb',buffering=0) as f:
                actual=pool_one_layer(f,offset+(layer-1)*pin['shape'][1]*5120*2,5120,step_groups(spans,0,5120),len(spans))
            assert np.array_equal(actual,expected)
    print('PASS grouped file addressing and exact BF16 conversion',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='gate':io_gate()
    else:build('Science',0)
