"""Build the retained-step FP32 feature bank on the pod's disposable local disk."""
import concurrent.futures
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

def build(domain, slot):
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
    workers = 8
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
            out=np.empty((b-a,64,5120),np.float32)
            stats=[]
            for layer in range(1,65):
                data0=read_visible(file,cached[sid]['data_offset'],p['shape'],layer,s[-1][1]-origin)
                x=pools(data0,s,origin,('step_exp',))['step_exp']
                assert x.shape==(b-a,5120) and np.isfinite(x).all()
                out[:,layer-1]=x
                if a<ntrain:stats.append(moments(x))
            bank[a:b]=out
            write(mark,dict(index=i,sid=sid,stats=stats))
        jobs=list(enumerate(rows))
    else:
        histories = [(part,m.old_data(domain,part)) for part in PARTS]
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
            proof=[]
            for part,old in histories:
                name=f'layer_{layer:02d}/reasoning_answer.bf16.npy'
                path=old.root/name
                pin=old.receipt['files'][name]
                assert pin['layer']==layer and path.stat().st_size==pin['bytes']
                header=np.load(path,mmap_mode='r',allow_pickle=False)
                assert header.dtype==np.dtype('<u2') and header.shape==(old.receipt['tokens'],5120)
                base=header.offset;header._mmap.close()
                with path.open('rb',buffering=0) as raw:
                    for offset,origin,sp,history,slots,steps in old.history:
                        sid=str(old.keys[slots.start]).rsplit(':',1)[0]
                        spans0=select_retained(sp,steps)
                        length=spans0[-1][1]-origin
                        raw.seek(base+offset*5120*2)
                        bits=np.fromfile(raw,dtype='<u2',count=length*5120)
                        assert bits.size==length*5120
                        visible=(bits.astype(np.uint32)<<16).view(np.float32).reshape(length,5120)
                        x=pools(visible,spans0,origin,('step_exp',))['step_exp']
                        put(sid,steps,x)
                proof.append(dict(old_split=part,source=str(path),bytes=pin['bytes'],pins=old.pins))
            assert seen==set(wanted)
            write(mark,dict(layer=layer,stats=stats.tolist(),proof=proof))
        jobs=list(range(1,65))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(produce,j) for j in jobs]
        for count,f in enumerate(concurrent.futures.as_completed(futures),1):
            f.result()
            if count%4==0 or count==len(jobs):
                write(ROOT/domain/'PREP.json',dict(done=count,total=len(jobs),time=time.time(),units='trajectories' if domain=='Science' else 'layers'))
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

def gate(domain):
    for part in PARTS:
        old=m.old_data(domain,part)
        for layer in (1,32,64):
            path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy'
            source=np.load(path,mmap_mode='r',allow_pickle=False)
            o,origin,sp,_,_,ids=old.history[len(old.history)//2]
            st=select_retained(sp,ids)[:1];n=st[-1][1]-origin
            with path.open('rb',buffering=0) as f:
                f.seek(source.offset+o*5120*2)
                bits=np.fromfile(f,dtype='<u2',count=n*5120)
            assert np.array_equal(source[o:o+n],bits.reshape(n,5120))
            visible=(bits.astype(np.uint32)<<16).view(np.float32).reshape(n,5120)
            ref=(source[o:o+n].astype(np.uint32)<<16).view(np.float32)
            assert np.array_equal(pools(visible,st,origin,('step_exp',))['step_exp'],pools(ref,st,origin,('step_exp',))['step_exp'])
            source._mmap.close()
    print('PASS source-offset and pooled FP32 equivalence',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='gate':gate(sys.argv[2])
    else:build(sys.argv[1],int(sys.argv[2]))
