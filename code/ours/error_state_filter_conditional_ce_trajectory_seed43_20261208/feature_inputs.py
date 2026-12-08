"""Exact frozen step-exp pools in chronological order, including unlabelled steps."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'a2_original'))
spec = importlib.util.spec_from_file_location('frozen_native', BASE / 'worker.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.HERE = HERE
m.SCRATCH = Path('/tmp/error_state_filter_conditional_ce_trajectory_seed43_20261208')
from pooling import pools


def cached_history(old, domain, part, layer):
    shared = Path('/workspace/qwen_relation/shared_cache/readouts_v1')
    index = shared / 'INDEX.json'
    if not index.is_file():
        return None
    pooling_sha = m.sha(BASE / 'a2_original/pooling.py')
    for entry in m.rd(index)['entries'].values():
        ident = entry['identity']
        keys = ('domain', 'split', 'layer', 'readout', 'pooling_source_sha256')
        if tuple(ident.get(k) for k in keys) != (domain, part, layer, 'step_exp_all_history', pooling_sha):
            continue
        if any(ident.get('inputs', {}).get(k) != old.pins[k] for k in ('receipt', 'offsets', 'history_index', 'positions')):
            continue
        path = Path(entry['path'])
        if not path.is_file():
            continue
        with (shared / (path.stem + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if not path.is_file():
                continue
            data = np.load(path, mmap_mode='r', allow_pickle=False)
            assert data.dtype == np.float32 and data.shape == (len(old.starts), 5120)
            assert data.flags.c_contiguous
            assert hashlib.sha256(memoryview(data).cast('B')).hexdigest() == entry['tensor_sha256']
            return data
    return None


def original_pools(domain, layer, wanted, put):
    proof = []
    for part in ('train', 'val', 'test'):
        old = m.old_data(domain, part)
        name = f'layer_{layer:02d}/reasoning_answer.bf16.npy'
        path = old.root / name
        pin = old.receipt['files'][name]
        assert pin['layer'] == layer and path.stat().st_size == pin['bytes']
        proof.append(dict(old_split=part, source=str(path), bytes=pin['bytes'], pins=old.pins))
        cached = cached_history(old, domain, part, layer)
        raw = None
        if cached is None:
            raw = np.load(path, mmap_mode='r', allow_pickle=False)
            assert raw.shape == (old.receipt['tokens'], 5120) and raw.dtype == np.dtype('<u2')
        for offset, origin, spans, history, slots, steps in old.history:
            sample = str(old.keys[slots.start]).rsplit(':', 1)[0]
            if sample not in wanted:
                continue
            if cached is None:
                count = spans[-1][1] - origin
                visible = (raw[offset:offset + count].astype(np.uint32) << 16).view(np.float32)
                values = pools(visible, spans, origin, ('step_exp',))['step_exp']
            else:
                values = np.array(cached[history], dtype=np.float32, copy=True)
            put(sample, steps, values)
        if raw is not None:
            raw._mmap.close()
        if cached is not None:
            cached._mmap.close()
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
        spans = row['all_spans']
        data = read_visible(path, verified[sid]['data_offset'], pin['shape'], layer, spans[-1][1] - row['origin'])
        result = pools(data, spans, row['origin'], ('step_exp',))['step_exp']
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
        from state_model import make_cosine
        self.data = {p: m.Dataset(domain, p) for p in parts}
        records = [r for d in self.data.values() for r in d.records]
        wanted = {r['sample_id']: r for r in records}
        assert len(wanted) == len(records)
        blocks = {}
        def put(sid, ids, values):
            assert sid not in blocks and ids == wanted[sid]['retained_original_step_ids']
            assert ids == sorted(set(ids)) and ids[0] >= 0 and ids[-1] < len(values)
            assert values.shape[1] == 5120 and values.dtype == np.float32 and np.isfinite(values).all()
            e = torch.from_numpy(values).to(device='cuda')
            blocks[sid] = (e, make_cosine(e), np.array(ids, dtype=np.int64))
        self.proof = science_pools(layer, records, put) if domain == 'Science' else original_pools(domain, layer, wanted, put)
        assert set(blocks) == set(wanted)
        self.rows = {}
        for p, data in self.data.items():
            self.rows[p] = [blocks[r['sample_id']] for r in data.records]
            print('INPUT', domain, layer, p, 'positions', len(data.y), 'history',
                  sum(len(b[0]) for b in self.rows[p]), flush=True)
