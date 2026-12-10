"""Run nine retained-step Delta v2 candidate searches on a shared, deadline-bound queue."""

import fcntl
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/qwen_relation/results") / HERE.name
CONTROL = ROOT / "control"
DOMAINS = ("Logic", "Factuality", "Science")
ARMS = ("both", "age", "content")
CELLS = [(domain, arm) for arm in ARMS for domain in DOMAINS]
TASKS = [(domain, arm, layer) for arm in ARMS for layer in range(1, 65) for domain in DOMAINS]
MIB = 2**20
GIB = 2**30
# Historical peak requirements from the preceding retained-pool Delta worker (bytes).
INITIAL_GPU = {"Logic": 1807912796, "Factuality": 1209050071, "Science": 5208235048}
INITIAL_RAM = {"Logic": 5413249351, "Factuality": 3421831659, "Science": 4299579473}


def write(path, data):
    temp = path.with_suffix(f".{os.getpid()}.pending")
    temp.write_text(json.dumps(data))
    temp.replace(path)


def key(task):
    domain, arm, layer = task
    return f"{domain}_{arm}_{layer:02d}" if layer else f"final_{domain}_{arm}"


def task_row(task):
    return dict(zip(("domain", "arm", "layer"), task))


def memory():
    cg = Path("/sys/fs/cgroup")
    system = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if (cg / "memory.max").exists():
        lim = (cg / "memory.max").read_text().strip()
        limit = system if lim == "max" else min(system, int(lim))
        stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        current = int((cg / "memory.current").read_text())
        cache = int(stat.get("file", 0)) - int(stat.get("shmem", 0))
    else:
        cg = cg / "memory"
        limit = min(system, int((cg / "memory.limit_in_bytes").read_text()))
        stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        current = int((cg / "memory.usage_in_bytes").read_text())
        cache = int(stat.get("total_cache", stat.get("cache", 0))) - int(stat.get("total_shmem", 0))
    return limit, current - max(0, cache)


def cpu():
    cg = Path("/sys/fs/cgroup")
    cpus = len(os.sched_getaffinity(0))
    if (cg / "cpu.max").exists():
        q, period = (cg / "cpu.max").read_text().split()
        stats = dict(line.split() for line in (cg / "cpu.stat").read_text().splitlines())
        return min(cpus, float(q)/int(period)) if q != "max" else cpus, int(stats["usage_usec"]) / 1e6
    cpu_dir = cg / "cpu"
    q = int((cpu_dir / "cpu.cfs_quota_us").read_text())
    period = int((cpu_dir / "cpu.cfs_period_us").read_text())
    ticks = int((cg / "cpuacct/cpuacct.usage").read_text()) / 1e9
    return min(cpus, q/period) if q > 0 else cpus, ticks


def io_pressure():
    path = Path("/sys/fs/cgroup/io.pressure")
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        kind, *fields = line.split()
        if kind == "full":
            return float(dict(f.split("=") for f in fields)["avg10"])
    return None


def gpu():
    line = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.total,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    total, used, utilization = map(float, line.split(","))
    return int(total * MIB), int(used * MIB), utilization


def gpu_process_usage():
    cmd = ["nvidia-smi", "--id=0", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    rows = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    sizes = {}
    if rows.returncode == 0:
        for line in rows.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 2 and all(part.isdigit() for part in parts):
                sizes[int(parts[0])] = int(parts[1]) * MIB
    return sizes


def pid_peak(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def local_process(pid, task):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    domain, arm, layer = task
    signature = [str(HERE / "train.py"), domain, str(layer), arm] if layer else [str(HERE / "finalize.py"), domain, arm]
    encoded = [arg.encode() for arg in signature]
    return any(args[i:i+len(encoded)] == encoded for i in range(len(args)))


def requeue_transient_fit(task, slot, pid, rc, deadline):
    if not task[2] or rc in (0, 75) or time.time() >= deadline - 180:
        return
    name = key(task)
    with (ROOT/"logs"/f"{name}.log").open("rb") as log:
        log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
        last = log.read().rstrip().splitlines()[-1:]
    transient = (b"OSError: [Errno 5] Input/output error", b"OSError: [Errno 116] Stale file handle",
                 b"TimeoutError: [Errno 110] Connection timed out", b"ConnectionResetError: [Errno 104]")
    if not last or not any(err in last[0] for err in transient):
        return
    with (CONTROL/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claim = CONTROL/f"CLAIM_{name}.json"
        retried = CONTROL/f"RETRY_ONCE_{name}.json"
        owner = json.loads(claim.read_text())
        if retried.exists() or owner["slot"] != slot or owner["pid"] != pid:
            return
        write(retried, dict(task=task_row(task), previous_pid=pid, slot=slot, time=time.time()))
        (CONTROL/f"EXIT_{name}.json").replace(CONTROL/f"FIRST_EXIT_{name}.json")
        claim.replace(CONTROL/f"FIRST_CLAIM_{name}.json")


def launch(task, slot, deadline):
    domain, arm, layer = task
    command = [str(HERE / "train.py"), domain, str(layer), arm, "--deadline", str(deadline - 100)] if layer else [
        str(HERE / "finalize.py"), domain, arm]
    with (ROOT / "logs" / (key(task) + ".log")).open("ab") as log:
        process = subprocess.Popen([sys.executable, "-u", *command], stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env={**os.environ, "OMP_NUM_THREADS":"1",
                                                                "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
    row = dict(task=task_row(task), slot=slot, pid=process.pid, host=os.environ["HOSTNAME"], time=time.time())
    write(CONTROL / f"CLAIM_{key(task)}.json", row)
    return process, process.pid


def ready_finals():
    pending = []
    for domain, arm in CELLS:
        cell = ROOT / domain / arm
        if not (cell/"INDEPENDENT_ACCEPTANCE.json").is_file() and len(list(cell.glob("layer_*/DONE.json"))) == 64:
            pending.append((domain, arm, 0))
    return pending


def restore(slot):
    active = {}
    with (CONTROL / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in CONTROL.glob("CLAIM_*.json"):
            owner = json.loads(path.read_text())
            if owner["slot"] != slot or owner["host"] != os.environ["HOSTNAME"]:
                continue
            meta = owner["task"]
            task = meta["domain"], meta["arm"], meta["layer"]
            if (CONTROL/f"EXIT_{key(task)}.json").is_file():
                continue
            if local_process(owner["pid"], task):
                active[task] = (None, owner["pid"])
            elif task[2] and not (ROOT/task[0]/task[1]/f"layer_{task[2]:02d}"/"DONE.json").is_file():
                # Restoring only a dead process on this same pod. Finalizers remain guarded
                # by their frozen one-shot TEST receipts and are never blindly retried.
                path.replace(CONTROL / f"RETIRED_{key(task)}_{time.time_ns()}.json")
    return active


def main(slot):
    CONTROL.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs").mkdir(exist_ok=True)
    deadline = float(json.loads((ROOT/"BUDGET.json").read_text())["deadline"])
    active = restore(slot)
    need_gpu, need_ram = dict(INITIAL_GPU), dict(INITIAL_RAM)
    peaks = defaultdict(lambda: [0, 0])
    previous_time = time.monotonic()
    _, last_cpu = cpu()
    last_admission = 0
    next_scan = 0
    finals = []
    done = set()
    released = False
    while time.time() < deadline - 50:
        now = time.time()
        for task, (proc, pid) in list(active.items()):
            if proc is None and local_process(pid, task):
                continue
            rc = proc.poll() if proc is not None else None
            if proc is not None and rc is None:
                continue
            marker = ROOT/task[0]/task[1]
            marker = marker/f"layer_{task[2]:02d}"/"DONE.json" if task[2] else marker/"INDEPENDENT_ACCEPTANCE.json"
            finished = marker.is_file()
            rc = rc if rc is not None else (0 if finished else 255)
            write(CONTROL/f"EXIT_{key(task)}.json",dict(task=task_row(task),slot=slot,returncode=rc,
                                                        done=finished,time=now))
            if not finished:
                requeue_transient_fit(task, slot, pid, rc, deadline)
            if finished and task[2]:
                done.add(task)
            del active[task]
        if now >= next_scan:
            finals = ready_finals()
            done = {(d,a,int(p.parent.name.split("_")[-1])) for d,a in CELLS
                    for p in (ROOT/d/a).glob("layer_*/DONE.json")}
            next_scan = now + 20
        if len(done) == len(TASKS) and all((ROOT/d/a/"INDEPENDENT_ACCEPTANCE.json").is_file() for d,a in CELLS):
            break
        total_gpu, used_gpu, utilization = gpu()
        total_ram, used_ram = memory()
        quota, cpu_time = cpu()
        sample_time = time.monotonic()
        cpu_fraction = (cpu_time-last_cpu) / max(0.01,sample_time-previous_time) / quota
        previous_time, last_cpu = sample_time,cpu_time
        pressure = io_pressure()
        by_pid = gpu_process_usage()
        for task, (_,pid) in active.items():
            d = task[0]
            peak = peaks[task]
            peak[0] = max(peak[0], by_pid.get(pid, 0))
            peak[1] = max(peak[1], pid_peak(pid))
            need_gpu[d] = max(need_gpu[d], int(peak[0]*1.16))
            need_ram[d] = max(need_ram[d], int(peak[1]*1.16))
        reserved_gpu = sum(need_gpu[t[0]] for t in active)
        reserved_ram = sum(need_ram[t[0]] for t in active)
        disk = os.statvfs("/tmp")
        free_disk = disk.f_bavail * disk.f_frsize
        admitted = None
        pending_elsewhere = False
        can_admit = (not (ROOT/"STOP").exists() and now < deadline-110 and now-last_admission >= 3
                     and len(active)<max(2,int(quota*1.5)) and (not active or cpu_fraction<0.88)
                     and (pressure is None or pressure<20) and free_disk > 512*MIB)
        if can_admit:
            with (CONTROL/"queue.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                claimed = {p.stem[6:] for p in CONTROL.glob("CLAIM_*.json")}
                candidates = [task for task in (*finals, *TASKS) if task not in done and key(task) not in claimed]
                pending_elsewhere = not candidates
                for task in candidates:
                    d = task[0]
                    if (max(used_gpu,reserved_gpu)+need_gpu[d] > total_gpu-max(1536*MIB,.1*total_gpu)
                        or max(used_ram,reserved_ram)+need_ram[d] > total_ram-max(2*GIB,.1*total_ram)):
                        continue
                    active[task] = launch(task,slot,deadline)
                    admitted = task_row(task)
                    last_admission = now
                    break
        write(CONTROL/f"LIVE_{slot}.json",dict(time=now,active=[dict(task=task_row(t),pid=v[1]) for t,v in active.items()],
              done=len(done), cpu_quota=quota,cpu_fraction=cpu_fraction,gpu_memory_used=used_gpu,gpu_utilization=utilization,
              host_limit=total_ram,host_working=used_ram,io_pressure=pressure,local_disk_free=free_disk,
              per_fit_gpu=need_gpu,per_fit_host=need_ram,admission=admitted))
        if not active and pending_elsewhere and (CONTROL/f"DRAIN_REQUEST_{slot}.json").is_file():
            released=True
            write(CONTROL/f"IDLE_RELEASE_{slot}.json",dict(slot=slot,time=now,unfinished_owned_elsewhere=True))
            break
        time.sleep(2)
    write(CONTROL/f"CONTROLLER_EXIT_{slot}.json",dict(slot=slot,time=time.time(),done=len(done),released=released,
          remaining=[task_row(t) for t in active]))


if __name__ == "__main__":
    main(int(sys.argv[1]))
