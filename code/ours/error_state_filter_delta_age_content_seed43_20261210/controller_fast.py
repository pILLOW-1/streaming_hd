"""Continue the existing queue, preserving running fits, with gated VAL on new layers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import controller as queue

reference_launch = queue.launch
reference_process = queue.local_process


def local_process(pid, task):
    if reference_process(pid, task):
        return True
    domain, arm, layer = task
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, ProcessLookupError):
        return False
    signature = [str(queue.HERE/'fit_fast.py').encode(), domain.encode(), str(layer).encode(), arm.encode()]
    return any(cmd[i:i+4] == signature for i in range(len(cmd)))


def launch(task, slot, deadline):
    domain, arm, layer = task
    leaf = queue.ROOT/domain/arm/f'layer_{layer:02d}'
    if not layer or ((leaf/'resume.pt').exists() and not (leaf/'VALIDATION_BACKEND.json').is_file()):
        return reference_launch(task,slot,deadline)
    command = [sys.executable,'-u',str(queue.HERE/'fit_fast.py'),domain,str(layer),arm,'--deadline',str(deadline-100)]
    with (queue.ROOT/'logs'/(queue.key(task)+'.log')).open('ab') as log:
        proc = subprocess.Popen(command, stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                env={**os.environ,'DELTA_WORKER_SLOT':str(slot),'OMP_NUM_THREADS':'1',
                                     'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    queue.write(queue.CONTROL/f'CLAIM_{queue.key(task)}.json',
                dict(task=queue.task_row(task),slot=slot,pid=proc.pid,host=os.environ['HOSTNAME'],time=time.time()))
    return proc, proc.pid


if __name__ == '__main__':
    queue.launch = launch
    queue.local_process = local_process
    queue.main(int(sys.argv[1]))
