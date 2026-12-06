"""Finite three-domain job, disjoint owners and measured GPU-memory admission."""
import os,sys,json,time,subprocess
from pathlib import Path
S=Path(__file__).resolve().parent;R=Path('/workspace/qwen_relation/results/correction_prefix_wd_simple_adam_seed43_20261206');ps={}
for d in ['Logic','Factuality','Science']:
 log=(R/'logs'/(d+'.log')).open('ab');p=subprocess.Popen([sys.executable,'-u',str(S/'worker.py'),'fit',d],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);ps[d]=(p,log)
while time.time()<json.loads((R/'BUDGET.json').read_text())['deadline']-70:
 live={d:dict(pid=p.pid,returncode=p.poll(),phase=json.loads((R/d/'PHASE.json').read_text())if(R/d/'PHASE.json').exists()else None,progress=json.loads((R/d/'PROGRESS.json').read_text())if(R/d/'PROGRESS.json').exists()else None)for d,(p,l)in ps.items()}
 (R/'control/LIVE.json').write_text(json.dumps(dict(time=time.time(),domains=live,done=sum((R/d/'DONE.json').exists()for d in ps))))
 if all(p.poll()is not None for p,l in ps.values()):break
 time.sleep(5)
if all((R/d/'DONE.json').exists()for d in ps):
 with(R/'logs/accept.log').open('ab')as log:result=subprocess.run([sys.executable,str(S/'accept.py')],stdout=log,stderr=subprocess.STDOUT)
 (R/'control/ACCEPT_EXIT.json').write_text(json.dumps(dict(returncode=result.returncode,time=time.time())))
