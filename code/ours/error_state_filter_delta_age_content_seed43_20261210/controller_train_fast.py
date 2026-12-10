"""Run new layer fits with the admitted TRAIN backend, adopting existing PIDs in place."""
import os
from pathlib import Path
import subprocess
import sys
import time

import controller as queue
import controller_fast as previous


def local_process(pid, task):
    if previous.local_process(pid,task):
        return True
    domain, arm, layer = task
    if not layer:
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError,ProcessLookupError):
        return False
    match = [str(queue.HERE/"fit_train_fast.py").encode(),domain.encode(),str(layer).encode(),arm.encode()]
    return any(args[i:i+4] == match for i in range(len(args)))


def launch(task, slot, deadline):
    domain, arm, layer = task
    leaf = queue.ROOT/domain/arm/f"layer_{layer:02d}"
    if not layer or (not (leaf/"TRAINING_BACKEND.json").is_file()
                     and any((leaf/n).is_file() for n in ("INPUT_PINS.json","resume.pt","VALIDATION_BACKEND.json","DONE.json"))):
        return previous.launch(task,slot,deadline)
    argv = [sys.executable,"-u",str(queue.HERE/"fit_train_fast.py"),domain,str(layer),arm,"--deadline",str(deadline-100)]
    with (queue.ROOT/"logs"/(queue.key(task)+".log")).open("ab") as log:
        proc = subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                env={**os.environ,"DELTA_WORKER_SLOT":str(slot),"OMP_NUM_THREADS":"1",
                                     "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
    queue.write(queue.CONTROL/f"CLAIM_{queue.key(task)}.json",dict(task=queue.task_row(task),slot=slot,pid=proc.pid,
                host=os.environ["HOSTNAME"],time=time.time()))
    return proc,proc.pid


if __name__ == "__main__":
    queue.launch = launch
    queue.local_process = local_process
    queue.main(int(sys.argv[1]))
