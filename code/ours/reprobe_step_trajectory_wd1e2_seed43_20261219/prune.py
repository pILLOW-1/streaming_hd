from pathlib import Path
import json,hashlib,os
r=Path('/workspace/qwen_relation/results/reprobe_step_trajectory_wd1e2_seed43_20261219')
arm='ReProbeStepWD'
def key(v):
 m=v['metrics'];return m['AUROC'],m['AP'],-m['BCE']
def prune():
 import fcntl
 with (r/'control/stage.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  removed=[]
  assert r.resolve()==r and not r.is_symlink()
  for d in ('Logic','Factuality','Science'):
   base=r/d
   a=[json.loads(f.read_text())[arm] for f in base.glob('*/frozen.json')]
   if not a:continue
   top=max(a,key=key)
   def path(v):return base/str(v['layer'])/arm/'best.pt'
   assert hashlib.sha256(path(top).read_bytes()).hexdigest()==top['sha']
   for v in a:
    if key(v)>=key(top):continue
    p=path(v)
    if not p.exists():continue
    assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha']
    assert hashlib.sha256((p.parent/'val.npz').read_bytes()).hexdigest()==v['valsha']
    assert p.resolve()==p and p.is_file() and not p.is_symlink()
    removed.append((d,v['layer'],p.stat().st_size))
    p.unlink()
  print(json.dumps(removed))
if __name__=='__main__':prune()

