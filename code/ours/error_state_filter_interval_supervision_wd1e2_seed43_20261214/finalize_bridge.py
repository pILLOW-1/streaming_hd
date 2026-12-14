"""Pause only new admission on one card, preserve fits, finalize one ready arm."""
import os,signal,sys,subprocess,json,time,fcntl
from pathlib import Path
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/error_state_filter_interval_supervision_wd1e2_seed43_20261214')
slot=int(sys.argv[1]);domain=sys.argv[2];size=sys.argv[3];row=json.loads((R/'control'/f'CACHE_ADOPTION_{slot}.json').read_text());pid=row['pid'];cmd=Path('/proc')/str(pid)/'cmdline';args=cmd.read_bytes().split(b'\0');assert any(str(S/n).encode()in args for n in ['controller.py','controller_fast.py','controller_measured.py','controller_measured_v2.py']) and str(slot).encode()in args
with(R/'control/queue.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);os.kill(pid,signal.SIGSTOP)
try:
 subprocess.run([sys.executable,str(S/'worker.py'),'finalize',domain],check=True)
 subprocess.run([sys.executable,str(S/'accept.py'),domain],check=True)
finally:
 try:
  if cmd.exists()and any(str(S/n).encode()in cmd.read_bytes().split(b'\0')for n in ['controller.py','controller_fast.py','controller_measured.py','controller_measured_v2.py']):os.kill(pid,signal.SIGCONT)
 except ProcessLookupError:pass
