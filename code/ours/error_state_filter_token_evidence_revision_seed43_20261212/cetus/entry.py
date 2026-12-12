import os,sys,json,hashlib,subprocess,shutil
from pathlib import Path
P=Path('/shared/homes/u26487468/agent_uncertainty_quantification')
S=Path(__file__).resolve().parent
R=P/'experiments/streaming_hd/runs'/S.name
mode=os.environ['MODE']
assert mode in ('gate','Math','Multi-hop')
D=Path('/scratch/u26487468/agent_uncertainty_quantification')/S.name/os.environ['PBS_JOBID']
D.mkdir(exist_ok=True,parents=True)
os.chdir(D)
for fn,h in json.loads((S/'pins.json').read_text()).items():
 assert hashlib.sha256((S/fn).read_bytes()).hexdigest()==h
 if fn.endswith('.py'):shutil.copy(S/fn,D/fn)
sys.path.insert(0,str(P/'workspaces/streaming_hd/pipelines/training/baselines_random622_20261120'))
card=['']
if mode!='gate':
 from gpu_admission import acquire
 card,lock=acquire(16000,R/'reports'/('GPU.'+mode+'.json'))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card[0],APPTAINERENV_CUDA_VISIBLE_DEVICES=card[0],APPTAINERENV_TMPDIR=str(D),APPTAINERENV_OMP_NUM_THREADS='1',APPTAINERENV_OPENBLAS_NUM_THREADS='1',APPTAINERENV_PYTHONPATH=str(P/'assets/runtime/streaming_step_622_20261104/pydeps'))
cmd=['/usr/bin/apptainer','exec']+([] if mode=='gate' else ['--nv'])+['--bind','/shared/homes/u26487468:/shared/homes/u26487468,/scratch:/scratch',str(P/'assets/runtime/streaming_native/vllm-openai-v0.30.0.sif'),'python3','-B','-u']
if mode=='gate':
 print('Z'*131072)
 cmd+=['-c',"import delta as t; t.init(); t.gate(); print('entry validated'); raise SystemExit(7)"]
else:cmd+=['delta.py',mode]
sys.exit(subprocess.run(cmd,env=env).returncode)
