from pathlib import Path
import sys,os,fcntl
dom,job=sys.argv[1:3]
dep=int(sys.argv[3])
r=Path('/workspace/qwen_relation/results')/Path.cwd().name/dom
assert (r/f'claim{dep}').exists() and not (r/str(dep)/'frozen.json').exists()
owner=(r/f'{job}.lock').open('a')
fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.argv[2]=job+'_retry'+sys.argv[4]
src=Path('train.py').read_text()
src=src.replace('for dep in range(1,65):','for dep in [int(sys.argv[3])]:').replace("  try:(root/f'claim{dep}').mkdir()","  try:(root/f'recovery{dep}_{sys.argv[4]}').mkdir()")
import feature_inputs as fi,events,torch
fi.trajectory=lambda x,dev:torch.from_numpy(x)
def prepare(rows,q=None):
 y=[]
 for item in rows:
  x=item.cuda()
  m=torch.zeros_like(x);m[1:]=x[:-1].cumsum(0)/torch.arange(1,len(x),device=x.device)[:,None]
  y.append((item,m.cpu()))
 return y
def block(rows,ids):
 z=[rows[i] for i in ids]
 return torch.cat([x for x,m in z]).cuda(),torch.cat([m for x,m in z]).cuda(),tuple(len(x) for x,m in z)
events.prepare=prepare;events.block=block
src=src.replace("for dep in [int(sys.argv[3])]:","for dep in [int(sys.argv[3])]+list(range(1,65)):").replace("  try:(root/f'recovery{dep}_{sys.argv[4]}').mkdir()","  try:(root/(f'recovery{dep}_{sys.argv[4]}' if dep==int(sys.argv[3]) else f'claim{dep}')).mkdir()")
exec(compile(src,'train.py','exec'),dict(__name__='__main__'))
