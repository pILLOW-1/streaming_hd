"""Stage a retained Science layer and verify its actual bytes against the shared-pool run."""
import hashlib
import os
import select
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from packed_host import PackedBatch, gate as check_batch
import feature_inputs as source
import worker_v4 as trainer
from source_cache import BASE, get_cache


def host_room(size):
    cg = Path('/sys/fs/cgroup')
    if (cg / 'memory.max').exists():
        stats = dict(row.split() for row in (cg / 'memory.stat').read_text().splitlines())
        limit = int((cg / 'memory.max').read_text())
        working = int((cg / 'memory.current').read_text()) - int(stats['file']) + int(stats['shmem'])
    else:
        cg /= 'memory'
        stats = dict(row.split() for row in (cg / 'memory.stat').read_text().splitlines())
        limit = int((cg / 'memory.limit_in_bytes').read_text())
        working = int((cg / 'memory.usage_in_bytes').read_text()) - int(stats['total_cache']) + int(stats.get('total_shmem', 0))
    system = dict(row.split(':', 1) for row in Path('/proc/meminfo').read_text().splitlines())
    return min(limit-working, int(system['MemAvailable'].split()[0])*1024) > size + 10*2**30


class VerifiedBank:
    def __init__(self, shape, directory, use_ram):
        self.shape = shape
        self.path = Path(directory) / 'retained.bin'
        self.memory = np.empty(shape, dtype='<u2') if use_ram else None
        self.writer = None if use_ram else self.path.open('wb', buffering=0)
        self.offset = 0

    def append(self, bits):
        end = self.offset + len(bits)
        if self.memory is not None:
            self.memory[self.offset:end] = bits
        else:
            block = memoryview(bits).cast('B')
            assert self.writer.write(block) == len(block)
        self.offset = end

    def verify(self, expected, promote):
        assert self.offset == self.shape[0]
        size = self.shape[0] * self.shape[1] * 2
        if self.writer is not None:
            self.writer.close()
            assert self.path.stat().st_size == size
            if promote:
                self.memory = np.empty(self.shape, dtype='<u2')
        digest = hashlib.sha256()
        if self.path.exists():
            dest = memoryview(self.memory).cast('B') if self.memory is not None else None
            slab = memoryview(bytearray(16 << 20)) if dest is None else None
            with self.path.open('rb', buffering=0) as reader:
                for off in range(0, size, 16 << 20):
                    n = min(size-off, 16 << 20)
                    block = dest[off:off+n] if dest is not None else slab[:n]
                    assert reader.readinto(block) == n
                    digest.update(block)
                    if dest is not None:
                        os.posix_fadvise(reader.fileno(), off, n, os.POSIX_FADV_DONTNEED)
        else:
            digest.update(memoryview(self.memory).cast('B'))
        assert digest.hexdigest() == expected, 'Retained BF16 bytes differ from verified reference'
        if self.memory is not None:
            return self.memory
        return np.memmap(self.path, dtype='<u2', mode='r', shape=self.shape)


class ScienceInputs:
    def __init__(self, domain, layer, parts, predecessor_fd):
        assert domain == 'Science' and parts == ['train', 'val']
        shared = trainer.ROOT.parent / 'error_state_filter_learnable_aggr_seed43_20261209' / domain / 'LearnableAggrCurrentStepFilter' / f'layer_{layer:02d}'
        ref = source.rd(shared / 'INPUT_PINS.json')
        assert (shared / 'DONE.json').is_file()
        for name in ('SPLIT.json', 'retained_history.py'):
            assert source.sha(source.HERE / name) == ref['files'][name] or (name == 'retained_history.py' and hashlib.sha256((source.HERE/name).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest() == ref['files'][name])
        assert source.sha(source.HERE / 'SPLIT.json') == source.rd(source.HERE / 'config.json')['split_sha256']
        self.domain = domain
        self.data = {p: source.m.Dataset(domain, p) for p in parts}
        manifest_hash = source.sha(BASE / 'SCIENCE_MANIFEST.json')
        close = source.rd(BASE / 'COPY_CLOSEOUT.json')
        assert close['status'] == 'COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
        manifest = {v['sample_id']: v for v in source.rd(BASE / 'SCIENCE_MANIFEST.json')['files']}
        identities = get_cache(manifest_hash)
        assert ref['sources'][0] == dict(manifest_SHA256=manifest_hash, originals_retained=True)
        self.proof = ref['sources']
        n = self.proof[-1]['retained_tokens']
        size = n * 5120 * 2
        paths = {}
        slices = {}
        for dataset in self.data.values():
            for row in dataset.records:
                sid = row['sample_id']
                assert sid not in paths
                pin = manifest[sid]
                path = Path(close['destination']) / pin['relative_path']
                st = path.stat()
                sig = identities[sid]['verified']
                assert sig['status'] == 'verified' and sig['SHA256'] == pin['SHA256']
                assert [st.st_size, st.st_mtime_ns, st.st_ino] == sig['signature'][:3]
                assert row['native_input_SHA256'] == pin['native_input_SHA256']
                spans = source.select_retained(row['all_spans'], row['retained_original_step_ids'])
                origin = row['origin']
                slices[sid] = [(int(left)-origin, int(right)-origin) for left,right in spans]
                length = slices[sid][-1][1]
                off = identities[sid]['data_offset'] + (layer-1)*pin['shape'][1]*5120*2
                paths[sid] = (path, off, origin, row['all_spans'], length)
        poll = select.poll()
        if predecessor_fd is not None:
            poll.register(predecessor_fd, select.POLLIN)
        waiting = predecessor_fd is not None and not poll.poll(0)
        self.cache = tempfile.TemporaryDirectory(prefix='learnable_tokens_', dir='/tmp')
        bank = VerifiedBank((n,5120), self.cache.name, not waiting and host_room(size))
        staged_in_memory = bank.memory is not None
        offsets = {}
        for part,dataset in self.data.items():
            for row,bits in source.prefetched(dataset.records,paths):
                sid = row['sample_id']
                begin = bank.offset
                lengths = []
                for left,right in slices[sid]:
                    assert 0 <= left < right <= len(bits)
                    bank.append(bits[left:right])
                    lengths.append(right-left)
                assert len(lengths) == len(row['step_hallucination']) == len(row['prefix_hallucination'])
                offsets[sid] = (begin,bank.offset,lengths)
        if waiting:
            deadline = source.rd(trainer.ROOT/'BUDGET.json')['deadline']-55
            while not poll.poll(1000):
                if time.time() > deadline or (trainer.ROOT/'STOP').exists():
                    raise SystemExit(0)
        self.bank = bank.verify(self.proof[-1]['retained_source_sha256'], bank.memory is None and predecessor_fd is not None and host_room(size))
        self.rows = {}
        for part,dataset in self.data.items():
            self.rows[part] = [(self.bank[a:b],lens) for row in dataset.records for a,b,lens in [offsets[row['sample_id']]]]
            assert sum(len(ls) for _,ls in self.rows[part]) == len(dataset.y)
        trainer.write(trainer.ROOT/domain/trainer.ARM/f'layer_{layer:02d}'/'INPUT_RUNTIME.json',
                      dict(verified_against='independently staged shared-pool input',
                           sha256=self.proof[-1]['retained_source_sha256'], staged_in_memory=staged_in_memory,
                           anonymous_bank=bank.memory is not None,pinned_batch=True,source_intact=True))


def gate():
    x = np.arange(32*17,dtype=np.uint16).reshape(32,17)
    blocks = [x[9:16],x[2:7],x[18:31]]
    want = np.concatenate(blocks)
    good = hashlib.sha256(want.tobytes()).hexdigest()
    for ram,promote in [(True,False),(False,False),(False,True)]:
        with tempfile.TemporaryDirectory() as td:
            b = VerifiedBank(want.shape,td,ram)
            for block in blocks:
                b.append(block)
            assert np.array_equal(b.verify(good,promote),want)
            try:
                b.verify('0'*64,False)
            except AssertionError:
                pass
            else:
                raise AssertionError('Bad destination checksum accepted')
    print('PASS: three storage paths preserve ordered BF16 bits and reject wrong SHA',flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'gate':
        gate();check_batch()
    else:
        if sys.argv[2]!="Science":
            trainer.fit(sys.argv[2],int(sys.argv[3]));sys.exit(0)
        layer,previous = map(int,sys.argv[3:5])
        try: fd = os.pidfd_open(previous) if previous else None
        except ProcessLookupError: fd = None
        try:
            trainer.Inputs = lambda domain,layer,parts: ScienceInputs(domain,layer,parts,fd)
            trainer.scores = PackedBatch()
            trainer.fit('Science',layer)
        finally:
            if fd is not None: os.close(fd)
