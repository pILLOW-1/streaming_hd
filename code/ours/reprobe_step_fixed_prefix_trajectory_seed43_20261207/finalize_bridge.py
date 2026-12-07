"""Pause only new admission on one card, preserve fits, finalize one ready arm."""
import os,signal,sys,subprocess,json,time,fcntl
from pathlib import Path
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/reprobe_step_fixed_prefix_trajectory_seed43_20261207')
slot=int(sys.argv[1]);domain=sys.argv[2];size=sys.argv[3];row=json.loads((R/'control'/f'CACHE_ADOPTION_{slot}.json').read_text());pid=row['pid'];cmd=Path('/proc')/str(pid)/'cmdline';args=cmd.read_bytes().split(b'\0');assert any(str(S/n).encode()in args for n in ['controller.py','controller_ram.py','controller_parallel.py','controller_prefetch.py','controller_balanced.py','controller_device_balance.py','controller_direct.py','controller_bounded_queue.py','controller_retries.py']) and str(slot).encode()in args
with(R/'control/queue.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);os.kill(pid,signal.SIGSTOP)
try:
 subprocess.run([sys.executable,str(S/'worker_finalizer.py'),'finalize',domain],check=True)
 subprocess.run([sys.executable,str(S/'accept.py'),domain],check=True)
finally:
 try:
  if cmd.exists()and any(str(S/n).encode()in cmd.read_bytes().split(b'\0')for n in ['controller.py','controller_ram.py','controller_parallel.py','controller_prefetch.py','controller_balanced.py','controller_device_balance.py','controller_direct.py','controller_bounded_queue.py','controller_retries.py']):os.kill(pid,signal.SIGCONT)
 except ProcessLookupError:pass
