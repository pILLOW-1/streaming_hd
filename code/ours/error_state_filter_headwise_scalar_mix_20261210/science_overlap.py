"""Release each Science split for its own stage after every contributing row is complete."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from prepare import BASE, HERE, LOCAL, ROOT, layout, m, write

def main():
    domain = 'Science'
    home = LOCAL / domain
    data, rows, spans, n = layout(domain)
    ntrain = len(data['train'].y)
    nt = len(data['train'].records)
    nv = len(data['val'].records)
    end = m.rd(ROOT/'BUDGET.json')['deadline']-45
    def wait_files(indices):
        pending = set(indices)
        while pending:
            if time.time() >= end:
                raise TimeoutError('Stage deadline reached')
            complete = {int(p.stem[4:]) for p in home.glob('row_*.json')}
            for i in pending & complete:
                record = m.rd(home/f'row_{i}.json')
                assert record['index']==i and record['sid']==rows[i]['sample_id']
                pending.remove(i)
            if pending:
                time.sleep(2.)
    wait_files(range(nt))
    stats = np.sum([m.rd(home/f'row_{i}.json')['stats'] for i in range(nt)],axis=0)
    mean,second = (stats/(ntrain*5120)).T
    sigma=np.sqrt(second-mean**2)
    assert mean.shape==(64,) and np.isfinite(sigma).all() and (sigma>0).all()
    proof=dict(domain=domain,shape=[n,64,5120],train_positions=ntrain,mean=mean.tolist(),std=sigma.tolist(),
               split_sha256=m.sha(HERE/'SPLIT.json'),pool_sha256=m.sha(BASE/'a2_original/pooling.py'))
    write(home/'train_ready.json',proof)
    log=ROOT/'logs/science_overlapped_fit.log'
    with log.open('ab') as stream:
        cmd=[sys.executable,'-u',str(HERE/'worker_overlap.py')]
        child=subprocess.Popen(cmd+['fit',domain],stdout=stream,stderr=stream)
        wait_files(range(nt,nt+nv))
        write(home/'val_ready.json',{'rows':nv})
        if child.wait():
            raise RuntimeError('Science fit failed; see training log')
        if not (ROOT/domain/'HeadwiseScalarMix/fusion/DONE.json').is_file():
            return
        while not (ROOT/domain/'BANK.json').is_file():
            if time.time()>=end:
                return
            time.sleep(1.)
        assert m.rd(ROOT/domain/'BANK.json')==proof
        subprocess.run(cmd+['finalize',domain],check=True,stdout=stream,stderr=stream)
        subprocess.run([sys.executable,'-u',str(HERE/'accept.py'),domain],check=True,stdout=stream,stderr=stream)

if __name__=='__main__':
    main()

