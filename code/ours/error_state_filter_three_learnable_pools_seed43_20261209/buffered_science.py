"""Train the same Science model using a reusable, bit-preserving host batch buffer."""
from pathlib import Path
import fcntl
import hashlib
import os
import select
import sys
import time
import numpy as np
import torch
import worker as trainer
from three_pools import gate_file


def anonymous_bank(inputs):
    old=inputs.bank
    size=old.nbytes
    cg=Path('/sys/fs/cgroup')
    if not (cg/'memory.max').exists():
        return False
    stat=dict(line.split() for line in (cg/'memory.stat').read_text().splitlines())
    limit=int((cg/'memory.max').read_text())
    working=int((cg/'memory.current').read_text())-int(stat['file'])+int(stat.get('shmem',0))
    system=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    available=int(system['MemAvailable'].split()[0])*1024
    if min(available,limit-working)<size+11*2**30:
        return False
    index={}
    for part,rows in inputs.rows.items():
        index[part]=[((arr.ctypes.data-old.ctypes.data)//old.strides[0],len(arr),lengths) for arr,lengths in rows]
    new=np.empty(old.shape,dtype=old.dtype)
    data=memoryview(new).cast('B')
    digest=hashlib.sha256()
    with open(old.filename,'rb',buffering=0) as stream:
        for off in range(0,size,16*2**20):
            piece=data[off:off+16*2**20]
            assert stream.readinto(piece)==len(piece)
            digest.update(piece)
            os.posix_fadvise(stream.fileno(),off,len(piece),os.POSIX_FADV_DONTNEED)
    assert digest.hexdigest()==inputs.proof[-1]['retained_source_sha256']
    inputs.rows={part:[(new[off:off+n],lens) for off,n,lens in rows] for part,rows in index.items()}
    inputs.bank=new
    return True


class PackedBatch:
    def __init__(self):
        self.buffer=None
    def __call__(self,model,rows,indices):
        chosen=[rows[i] for i in indices]
        n=sum(len(row) for row,_ in chosen)
        if self.buffer is None or self.buffer.shape[0]<n:
            self.buffer=None
            self.buffer=torch.empty((n,chosen[0][0].shape[1]),dtype=torch.int16,pin_memory=True)
        view=self.buffer[:n]
        out=view.numpy().view(np.uint16)
        offset=0
        for row,_ in chosen:
            out[offset:offset+len(row)]=row
            offset+=len(row)
        tokens=view.to(model.step.weight.device,non_blocking=False).view(torch.bfloat16)
        sizes=[n for _,lengths in chosen for n in lengths]
        trajectories=[len(lengths) for _,lengths in chosen]
        if gate_file.is_file():
            return model.tokenwise_events(tokens,sizes,trajectories)
        return model.forward_batch_events(model.pool(tokens,sizes),trajectories)


def gate():
    # Exercise non-contiguous slices, both trajectory boundaries, and buffer reuse.
    from three_pools import Detector,scores
    rng=np.random.default_rng(41)
    bank=rng.integers(0,65536,(45,32),dtype=np.uint16)
    bank=(bank%3450+12500).astype(np.uint16)
    rows=[(bank[3:10],[2,5]),(bank[15:26],[3,5,3]),(bank[29:33],[4])]
    packed=PackedBatch()
    model=Detector(32).cuda().eval()
    with torch.no_grad():
        for ids in ([1,0],[2],[0,2,1]):
            want=np.concatenate([rows[i][0] for i in ids])
            a=packed(model,rows,ids)
            assert np.array_equal(packed.buffer[:len(want)].numpy().view(np.uint16),want)
            torch.testing.assert_close(a,scores(model,rows,ids),rtol=0,atol=0)
    print('Pinned BF16 batches and event outputs are bit-identical',flush=True)


def run(layer,predecessor):
    original=trainer.Inputs
    try: fd=os.pidfd_open(predecessor) if predecessor else None
    except ProcessLookupError:fd=None
    def inputs(domain,selected,parts):
        data=original(domain,selected,parts)
        if fd is not None:
            with open(data.bank.filename,'rb')as bank:
                os.posix_fadvise(bank.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            poll=select.poll();poll.register(fd,select.POLLIN)
            end=trainer.m.rd(trainer.ROOT/'BUDGET.json')['deadline']-55
            while not poll.poll(1000):
                if time.time()>end or (trainer.ROOT/'STOP').exists():raise SystemExit(0)
        use_ram=anonymous_bank(data)
        trainer.write(trainer.ROOT/domain/trainer.ARM/f'layer_{selected:02d}'/'INPUT_RUNTIME.json',
                      dict(sha256=data.proof[-1]['retained_source_sha256'],anonymous_bank=use_ram,
                           pinned_batch=True,source_intact=True))
        return data
    trainer.Inputs=inputs
    trainer.scores=PackedBatch()
    try:trainer.fit("Science",layer)
    finally:
        if fd is not None:os.close(fd)

if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    else:
        import runpy
        runpy.run_path(str(Path(__file__).with_name('science_verified_input.py')),run_name='__main__')
