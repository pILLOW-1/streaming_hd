from pathlib import Path
import json,sys,concurrent.futures
rroot=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(rroot/'code'));import runpod_control as r
script='''from pathlib import Path
import os,json
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');rows=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  args=(p/'cmdline').read_bytes().split(bytes([0]));stat=(p/'stat').read_text().split();names=[n for n in ['worker.py','worker_v2.py','worker_host.py']if str(root/'code'/n).encode()in args]
  if not names or stat[2]=='Z':continue
  j=args.index(str(root/'code'/names[0]).encode())
  if args[j+1]!=b'fit':continue
  d=args[j+2].decode();l=int(args[j+3]);fds=[]
  for f in(p/'fd').iterdir():
   try:
    target=os.readlink(f)
    if target==str(root/d/'HaMIStepPreviousState'/f'layer_{l:02d}'/'.lock'):
     fds.append(dict(target=target,info=(p/'fdinfo'/f.name).read_text()))
   except(FileNotFoundError,ProcessLookupError):pass
  rows.append(dict(domain=d,layer=l,pid=int(p.name),entry=names[0],state=stat[2],fit_lock_fds=fds))
 except(FileNotFoundError,ProcessLookupError):pass
print(json.dumps(rows))
'''
with concurrent.futures.ThreadPoolExecutor(4)as ex:rows=list(ex.map(lambda i:dict(slot=i,processes=json.loads(r.python(i,script,30))),range(4)))
(rroot/'runtime/FIT_LOCK_AUDIT.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows))
