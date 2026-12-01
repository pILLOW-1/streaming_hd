import os,sys,time,json,subprocess,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;slot=sys.argv[1];active={};env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
assert json.loads((ROOT/'reports/INPUT_GATE.json').read_text())['status']=='PASS'
with(ROOT/f'controller{slot}.lock').open('a')as owner:
 fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  for key,(p,lock,log)in list(active.items()):
   if p.poll()is None:continue
   log.close();lock.close();del active[key]
   assert (ROOT/key[0]/f'layer_{key[1]:02d}'/'DONE.json').exists(),(key,p.returncode)
  pending=[(d,l)for l in range(1,65)for d in ['Logic','Factuality']if not(ROOT/d/f'layer_{l:02d}'/'DONE.json').exists()]
  if not pending and not active:break
  if len(active)<12:
   for d,l in pending:
    if(d,l)in active:continue
    folder=ROOT/d/f'layer_{l:02d}';folder.mkdir(parents=True,exist_ok=True);lock=(folder/'.dispatch.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    if(folder/'DONE.json').exists():lock.close();continue
    log=(ROOT/'logs'/f'{d}.{l:02d}.slot{slot}.log').open('a');p=subprocess.Popen([sys.executable,'-u',str(ROOT/'code/worker.py'),'fit',d,str(l)],stdout=log,stderr=subprocess.STDOUT,env=env);active[(d,l)]=(p,lock,log);break
  temp=ROOT/f'LIVE_{slot}.pending';temp.write_text(json.dumps(dict(time=time.time(),active=[dict(domain=d,layer=l,pid=p.pid)for(d,l),(p,_,_)in active.items()],completed={d:sum((ROOT/d/f'layer_{l:02d}'/'DONE.json').exists()for l in range(1,65))for d in ['Logic','Factuality']})));temp.replace(ROOT/f'LIVE_{slot}.json');time.sleep(.3)
 if slot=='0':
  for d in ['Logic','Factuality']:subprocess.run([sys.executable,'-u',str(ROOT/'code/worker.py'),'finalize',d],check=True,env=env)
 (ROOT/f'CONTROLLER_COMPLETE_{slot}.json').write_text(json.dumps({'time':time.time()}))
