from pathlib import Path
import sys,json,hashlib
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
runner=r'''from pathlib import Path
import os,signal,json,time,subprocess,hashlib
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');receipt=root/'control/FACT_EVAL_RESERVATION.json';assert not receipt.exists()
arm='HaMIStepPreviousState';fact=root/'Factuality'/arm
assert len(list(fact.glob('layer_*/DONE.json')))==64
assert not(fact/'TEST_STARTED.json').exists()and not(fact/'TEST_COMPLETE.json').exists()
pid=json.loads((root/'control/LAUNCH_3.json').read_text())['PID'];assert str(root/'code/controller_v2.py').encode()in(Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes([0]))
active=json.loads((root/'control/LIVE_3.json').read_text())['active']
profiles=[json.loads(p.read_text())for p in fact.glob('layer_*/RESOURCE_PROFILE.json')];peak=max(p['gpu_peak_bytes']for p in profiles)/2**20+600;host=max(p['host_peak_bytes']for p in profiles)
state=dict(status='RESERVING_NEXT_REFILL_SLOT_FITS_UNINTERRUPTED',controller_PID=pid,slot=3,active=active,started=time.time(),TEST_started=False)
def save():receipt.write_text(json.dumps(state,indent=2))
def terminate(signum,frame):raise SystemExit('Terminated reservation; resume admission')
signal.signal(signal.SIGTERM,terminate)
try:
 os.kill(pid,signal.SIGSTOP);save();deadline=time.monotonic()+180
 while True:
  unfinished=[x for x in active if not(root/x['domain']/arm/f"layer_{x['layer']:02d}"/'DONE.json').exists()]
  ready=all((root/x['domain']/arm/f"layer_{x['layer']:02d}"/'RESOURCE_PROFILE.json').is_file()for x in unfinished)
  free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  cg=Path('/sys/fs/cgroup')
  if(cg/'memory.current').exists():
   stats=dict(x.split()for x in(cg/'memory.stat').read_text().splitlines());used=max(0,int((cg/'memory.current').read_text())-max(0,int(stats.get('file',0))-int(stats.get('shmem',0))));limit=int((cg/'memory.max').read_text())
  else:
   cg=cg/'memory';stats=dict(x.split()for x in(cg/'memory.stat').read_text().splitlines());used=max(0,int((cg/'memory.usage_in_bytes').read_text())-max(0,int(stats.get('total_cache',stats.get('cache',0)))-int(stats.get('total_shmem',stats.get('shmem',0)))));limit=int((cg/'memory.limit_in_bytes').read_text())
  if len(unfinished)<=2 and ready and free>peak+900 and used+host<.84*limit:break
  assert time.monotonic()<deadline,'No safe evaluation slot within bounded reservation'
  time.sleep(2)
 state.update(status='RUNNING_ONCE_FROZEN_FACT_TEST',unfinished=unfinished,GPU_free_MiB=free,measured_training_upper_bound_MiB=peak,host_used=used,host_upper_bound=host,host_limit=limit,TEST_started=True);save()
 rows=[json.loads((fact/f'layer_{l:02d}'/'DONE.json').read_text())for l in range(1,65)]
 winner=max(rows,key=lambda r:(r['metrics']['mean_AUROC'],r['metrics']['mean_AP'],-r['metrics']['mean_BCE']))
 pin=fact/f"layer_{winner['layer']:02d}"/'WORKER_ENTRY.json';entry=json.loads(pin.read_text())['entry']if pin.exists()else'worker.py'
 subprocess.run(['/opt/ss_venv/bin/python','-u',str(root/'code'/entry),'finalize','Factuality',arm],check=True,timeout=300)
 assert(fact/'TEST_COMPLETE.json').is_file();state.update(status='FACT_TEST_COMPLETE',completed=time.time());save()
finally:
 os.kill(pid,signal.SIGCONT);state.update(controller_resumed=True,resumed=time.time());save()
'''
launch='''from pathlib import Path
import subprocess,os,json,hashlib
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');assert not(root/'control/FACT_EVAL_RESERVATION_LAUNCH.json').exists()
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
runner=__RUNNER__
p=subprocess.Popen(['nohup','/opt/ss_venv/bin/python','-u','-c',runner],env=env,stdin=subprocess.DEVNULL,stdout=(root/'logs/fact_eval_reservation.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(slot=3,PID=p.pid,driver_SHA256=hashlib.sha256(runner.encode()).hexdigest(),max_wait_seconds=180,max_TEST_seconds=300,healthy_fit_processes_unsignalled=True,controller_resume_in_finally=True)
(root/'control/FACT_EVAL_RESERVATION_LAUNCH.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('__RUNNER__',repr(runner))
v=json.loads(r.python(3,launch,30));(root/'runtime/FACT_EVAL_RESERVATION_LAUNCH.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
