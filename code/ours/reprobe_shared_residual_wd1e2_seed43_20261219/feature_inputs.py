"""Local and retained-prefix step-exp pools for retained positions in chronological order."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from retained_history import select_retained, trajectory

HERE = Path(__file__).resolve().parent
BASE = Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'a2_original'))
spec = importlib.util.spec_from_file_location('frozen_native', BASE / 'worker.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.HERE = HERE
m.SCRATCH = Path('/tmp') / HERE.name
import torch

def pools(visible,spans,origin,methods):
 vals=[]
 for a,b in spans:
  assert 0<=a-origin<b-origin<=len(visible)
  vals.append(visible[a-origin:b-origin])
 bag=np.concatenate(vals)
 assert np.isfinite(bag).all()
 return torch.from_numpy(bag).bfloat16(),[len(t) for t in vals]

def original_pools(domain, layer, wanted, put):
    proof = []
    for part in ('train', 'val', 'test'):
        old = m.old_data(domain, part)
        name = f'layer_{layer:02d}/reasoning_answer.bf16.npy'
        path = old.root / name
        pin = old.receipt['files'][name]
        assert pin['layer'] == layer and path.stat().st_size == pin['bytes']
        proof.append(dict(old_split=part, source=str(path), bytes=pin['bytes'], pins=old.pins))
        raw = np.load(path, mmap_mode='r', allow_pickle=False)
        try:
            assert raw.shape == (old.receipt['tokens'], 5120) and raw.dtype == np.dtype('<u2')
            for offset, origin, spans, history, slots, steps in old.history:
                sample = str(old.keys[slots.start]).rsplit(':', 1)[0]
                if sample not in wanted:
                    continue
                retained_spans = select_retained(spans, steps)
                count = retained_spans[-1][1] - origin
                visible = (raw[offset:offset + count].astype(np.uint32) << 16).view(np.float32)
                values = pools(visible, retained_spans, origin, None)
                put(sample, steps, values)
        finally:
            raw._mmap.close()
    return proof


def science_pools(layer, records, put):
    from direct_io import read_visible
    from source_cache import get_cache
    base = Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203')
    manifest = base / 'SCIENCE_MANIFEST.json'
    digest = m.sha(manifest)
    verified = get_cache(digest)
    close = m.rd(base / 'COPY_CLOSEOUT.json')
    assert close['status'] == 'COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
    pins = {r['sample_id']: r for r in m.rd(manifest)['files']}
    def read(row):
        sid = row['sample_id']
        pin = pins[sid]
        path = Path(close['destination']) / pin['relative_path']
        stat = path.stat()
        v = verified[sid]['verified']
        assert v['status'] == 'verified' and v['SHA256'] == pin['SHA256']
        assert [stat.st_size, stat.st_mtime_ns, stat.st_ino] == v['signature'][:3]
        assert row['native_input_SHA256'] == pin['native_input_SHA256']
        spans = select_retained(row['all_spans'], row['retained_original_step_ids'])
        data = read_visible(path, verified[sid]['data_offset'], pin['shape'], layer, spans[-1][1] - row['origin'])
        result = pools(data, spans, row['origin'], None)
        return sid, row['retained_original_step_ids'], result
    # Bound the number of pending host-side pools even if the first file is slow.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(records), 4):
            for sid, ids, values in pool.map(read, records[start:start+4]):
                put(sid, ids, values)
    return [dict(manifest_sha256=digest, copy_sha256=m.sha(base / 'COPY_ACCEPTANCE.json'),
                 originals_retained=True)]


class Inputs:
    def __init__(self, domain, layer, parts):
        config = m.rd(HERE/'config.json')
        if m.sha(HERE/'SPLIT.json') != config['split_sha256']:
            raise ValueError('Split manifest does not match the retained-step experiment')
        self.data = {p: m.Dataset(domain, p) for p in parts}
        records = [r for d in self.data.values() for r in d.records]
        wanted = {r['sample_id']: r for r in records}
        assert len(wanted) == len(records)
        blocks = {}
        offsets={}
        if domain=='Science':
            import tempfile,os
            pos=0
            for r in records:
                spans=select_retained(r['all_spans'],r['retained_original_step_ids'])
                n=sum(b-a for a,b in spans)
                offsets[r['sample_id']]=(pos,pos+n)
                pos+=n
            fd,name=tempfile.mkstemp(dir='/tmp')
            os.close(fd)
            bank=torch.from_file(name,shared=True,size=pos*5120,dtype=torch.bfloat16).view(-1,5120)
            os.unlink(name)
            print('Mapped tokens',pos,flush=True)
        def put(sid, ids, values):
            assert sid not in blocks and ids == wanted[sid]['retained_original_step_ids']
            record = wanted[sid]
            for name in ('step_hallucination', 'prefix_hallucination'):
                labels = record[name]
                assert len(labels) == len(ids) and all(v in (0, 1) for v in labels)
            assert len(values[1])==len(ids)
            if offsets:
                lo,hi=offsets[sid]
                bank[lo:hi].copy_(values[0])
                values=bank[lo:hi],values[1]
            blocks[sid]=values
        self.proof = science_pools(layer, records, put) if domain == 'Science' else original_pools(domain, layer, wanted, put)
        assert set(blocks) == set(wanted)
        self.rows = {}
        for p, data in self.data.items():
            self.rows[p] = [blocks[r['sample_id']] for r in data.records]
            retained_count = sum(len(features[1]) for features in self.rows[p])
            assert retained_count == len(data.y)
            print('INPUT', domain, layer, p, 'positions', retained_count, flush=True)
