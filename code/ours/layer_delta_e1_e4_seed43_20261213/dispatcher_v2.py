from pathlib import Path
import sys,os,json,subprocess,time,fcntl,shutil
S=Path('/workspace/streaming_hd/ours/layer_delta_e1_e4_seed43_20261213')
R=Path('/workspace/qwen_relation/results')/S.name
local=Path('/tmp')/S.name/'pooled'
C=R/'control';slot=int(sys.argv[1])
domains=['Logic','Factuality','Science']
arms=['E1','E2','E3','E4']
def write(p,a):
 q=p.with_suffix('.pending'+str(os.getpid()));q.write_text(json.dumps(a));q.replace(p)
def mem():
 p=Path('/sys/fs/cgroup')
 if (p/'memory.max').exists():
  st=dict(x.split() for x in (p/'memory.stat').read_text().splitlines())
  return int((p/'memory.max').read_text())/2**30,(int((p/'memory.current').read_text())-int(st['file'])+int(st.get('shmem',0)))/2**30
 p=p/'memory';st=dict(x.split() for x in (p/'memory.stat').read_text().splitlines())
 return int((p/'memory.limit_in_bytes').read_text())/2**30,(int((p/'memory.usage_in_bytes').read_text())-int(st.get('total_cache',0)))/2**30
def gpu():
 return list(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')))
deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
def launch(key):
 cmd,d,l=key
 log=(R/'logs'/f'{slot}_{cmd}_{d}_{l}.log').open('ab')
 p=subprocess.Popen([sys.executable,'-u',str(S/'delta.py'),cmd,d,str(l)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
 log.close();active[key]=p
def ready(d,l):return (local/d/str(l)/'ok').exists()
def done(d,l):return (C/f'finished_{d}_{l}.json').exists()
def accepted(d,a):return (R/d/a/'INDEPENDENT_ACCEPTANCE.json').exists()
def inputorder(d):
 seq=[]
 for l in layers:
  for k in (0,1,4,8,16):
   if l>k and l-k not in seq:seq.append(l-k)
 return seq
class LiveWorker:
 def __init__(self,p):self.p=p
 def poll(self):
  try:return None if (self.p/'stat').read_text().split(') ')[1][0]!='Z' else 0
  except FileNotFoundError:return 0
 def wait(self):
  while self.poll() is None:time.sleep(1)
def inherit():
 a={}
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:v=p.read_bytes().decode().split(chr(0))
  except (OSError,UnicodeError):continue
  if len(v)>=6 and v[2]==str(S/'delta.py'):
   k=v[3],v[4],v[5] if v[3]=='final' else int(v[5])
   assert k not in a
   a[k]=LiveWorker(p.parent)
 print('Inherited',list(a),flush=True)
 return a
def main():
 global layers,active
 sh=json.loads((C/'shards.json').read_text())
 layers=sh[str(slot)]
 active=inherit();fail={};stop=False;last=0
 inputs=inputorder('Science')
 while time.time()<deadline-90:
  for key,p in list(active.items()):
   rc=p.poll()
   if rc is None:continue
   del active[key]
   if rc:
    name='_'.join(map(str,key));fail[name]=fail.get(name,0)+1
    print('FAILED',name,rc,flush=True)
  if (R/'STOP').exists():break
  total,used,util=gpu();ram,working=mem();disk=shutil.disk_usage('/tmp').free/2**30
  nt=sum(k[0]!='cache' for k in active)
  nc=len(active)-nt
  if all(accepted(d,a) for d in domains for a in arms):break
  if (C/f'DRAIN_{slot}').exists() and not active:break
  train=[('train',d,l) for d in domains for l in layers if not done(d,l) and all(ready(d,l-k) for k in (0,1,4,8,16) if l>k)]
  pending=[('cache',d,l) for l in inputs for d in ['Science','Logic','Factuality'] if not ready(d,l)]
  def valid(key):return key not in active and fail.get('_'.join(map(str,key)),0)<2
  nxt=None
  if working<ram-5 and used<total-3500 and nt<5 and not any(k[0]=='train' and k[1]=='Science' for k in active):
   with (C/'queue.lock').open('a')as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for d in domains:
     if not all(done(d,i)for i in range(2,65)):continue
     for a in arms:
      marker=C/f'FINAL_{d}_{a}.json'
      if nt==0 and not marker.exists() and not accepted(d,a) and not any(k[0]=='final' for k in active):
       write(marker,dict(slot=slot,time=time.time()));nxt=('final',d,a);break
     if nxt:break
   if nxt is None and util<95 and not any(k[0]=='final' for k in active):
    for key in train:
     if not valid(key):continue
     def reserve(d):return {'Science':25800,'Logic':6600,'Factuality':3550}[d]
     current=sum(reserve(d) if cmd=='train' else 4800 for cmd,d,l in active if cmd!='cache')
     if nt==0 or max(current,used)+reserve(key[1])<total-1400:
      nxt=key;break
  cap=min(7,max(2,int(ram/7)))
  if nxt is None and nc<cap and working<ram-6 and disk>3:
   nxt=next((k for k in pending if valid(k)),None)
  if nxt:launch(nxt)
  write(C/f'LIVE_{slot}.json',dict(time=time.time(),slot=slot,active=[list(k) for k in active],gpu=[total,used,util],ram=[round(ram),round(working)],disk=round(disk),fail=fail,cache=len(inputs)*3-len(pending),needed=len(inputs)*3,remaining=sum(not done(d,l) for d in domains for l in layers)))
  time.sleep(1 if nxt else 2)
 for p in active.values():p.wait()
 write(C/f'EXIT_{slot}.json',dict(time=time.time(),failed=fail))
main()

