"""Finite CPU queue; one owner per layer, shared extraction across three probes."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/correction_readout_raw_probe_seed43_20261206');ctl=ROOT/'control';slot=int(sys.argv[1])
def rd(p):return json.loads(p.read_text())
def save(p,v):
 q=p.with_name(p.name+'.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def mem():
 p=Path('/sys/fs/cgroup')
 if (p/'memory.max').exists():
  lim=int((p/'memory.max').read_text());s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());used=int((p/'memory.current').read_text());return lim,used-max(0,int(s.get('file',0))-int(s.get('shmem',0)))
 p=p/'memory';s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());return int((p/'memory.limit_in_bytes').read_text()),int((p/'memory.usage_in_bytes').read_text())-int(s.get('total_cache',s.get('cache',0)))+int(s.get('total_shmem',s.get('shmem',0)))
def cpu():
 p=Path('/sys/fs/cgroup')
 if (p/'cpu.max').exists():
  q,per=(p/'cpu.max').read_text().split();s=dict(x.split() for x in (p/'cpu.stat').read_text().splitlines());return float(q)/float(per) if q!='max' else os.cpu_count(),int(s['usage_usec'])/1e6
 p=p/'cpu';q=int((p/'cpu.cfs_quota_us').read_text());per=int((p/'cpu.cfs_period_us').read_text());return q/per if q>0 else os.cpu_count(),int(Path('/sys/fs/cgroup/cpuacct/cpuacct.usage').read_text())/1e9
plan=rd(HERE/'SPLIT.json');need={}
for domain in ['Science','Logic','Factuality']:
 n=0;longest=0
 for r in plan['domains'][domain]['records']:
  if r['split'] not in ['train','val']:continue
  prev=dict(zip(r['retained_original_step_ids'],r['prefix_hallucination']));ids=[i for i,y in zip(r['retained_original_step_ids'],r['step_hallucination']) if i>0 and prev.get(i-1,0)==1 and y==0]
  n+=len(ids)
  if ids and 'all_spans' in r:longest=max(longest,r['all_spans'][max(ids)][1]-r['origin'])
 need[domain]=int(n*5120*4*7+longest*5120*6+650*2**20)
tasks=[dict(domain=d,layer=l) for l in range(1,65) for d in ['Science','Logic','Factuality']];active={};last_admit=0;last_t=time.time();quota,last_cpu=cpu();hist=[]
quota=min(quota,6)
class Adopted:
 def __init__(self,pid,task):self.pid=pid;self.task=task
 def poll(self):
  p=Path('/proc')/str(self.pid)
  if not p.exists() or p.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):return 0 if (ROOT/self.task['domain']/f"layer_{self.task['layer']:02d}/DONE.json").exists() else 255
  args=p.joinpath('cmdline').read_bytes().split(b'\0');assert str(HERE/'worker.py').encode() in args and self.task['domain'].encode() in args;return None
for q in ctl.glob('CLAIM_*.json'):
 v=rd(q);t=v['task']
 if v['slot']!=slot or (ROOT/t['domain']/f"layer_{t['layer']:02d}/DONE.json").exists() or (ctl/('EXIT_'+t['domain']+'_'+str(t['layer'])+'.json')).exists():continue
 proc=Adopted(v['pid'],t);assert proc.poll() is None,'Inspect missing task owner before recovery';active[t['domain']+'_'+str(t['layer'])]=dict(task=t,p=proc,log=None)
need['Science']=max(need['Science']-700*2**20,13000*2**20)
save(ctl/('CPU_ADMISSION_PLAN_'+str(slot)+'.json'),dict(need=need,cpu_quota=quota,host=mem(),normalization='NONE'))
while time.time()<rd(ROOT/'BUDGET.json')['deadline']-65:
 for key,v in list(active.items()):
  rc=v['p'].poll()
  if rc is not None:
   save(ctl/('EXIT_'+key+'.json'),dict(task=v['task'],returncode=rc,time=time.time()));v['log'].close() if v['log'] is not None else None;del active[key]
 now=time.time();quota,cu=cpu();quota=min(quota,6);fraction=(cu-last_cpu)/max(now-last_t,.001)/quota;last_cpu=cu;last_t=now;limit,working=mem()
 done=sum((ROOT/t['domain']/f"layer_{t['layer']:02d}/DONE.json").exists() for t in tasks)
 accepted=[d for d in need if (ROOT/d/'INDEPENDENT_ACCEPTANCE.json').exists()]
 if (len(accepted)==3 or False) and not active:break
 # Free resources admit ready once-only selected TEST before more candidates.
 candidate=[]
 for d in need:
  if sum((ROOT/d/f'layer_{l:02d}/DONE.json').exists() for l in range(1,65))==64 and not (ctl/('FINAL_'+d+'.json')).exists():candidate.append(dict(domain=d,layer=0))
 candidate+=tasks
 if now-last_admit>5 and len(active)<min(8,max(1,int(quota))) and (not active or fraction<.85):
  with (ctl/'queue.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   for t in candidate:
    d,l=t['domain'],t['layer'];key=d+'_'+str(l);claim=ctl/(('CLAIM_'+key if l else 'FINAL_'+d)+'.json')
    if claim.exists() or (l and (ROOT/d/f'layer_{l:02d}/DONE.json').exists()):continue
    reserved=sum(need[v['task']['domain']] for v in active.values())
    if max(working,reserved)+need[d]>limit-1500*2**20:continue
    log=(ROOT/'logs'/(key+'.log')).open('ab')
    args=[sys.executable,'-u',str(HERE/'worker_gpu.py'),'fit',d,str(l)] if l else ['bash','-lc',sys.executable+' -u '+str(HERE/'worker_gpu.py')+' finalize '+d+' && '+sys.executable+' '+str(HERE/'accept.py')+' '+d]
    p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    save(claim,dict(slot=slot,pid=p.pid,task=t,time=now));active[key]=dict(task=t,p=p,log=log);last_admit=now;hist.append(dict(task=t,time=now,workers=len(active),cpu_fraction=fraction,host_working=working));break
 save(ctl/f'LIVE_{slot}.json',dict(time=now,done=done,accepted=accepted,active=[dict(task=v['task'],pid=v['p'].pid) for v in active.values()],cpu_quota=quota,cpu_fraction=fraction,host_limit=limit,host_working=working,need=need,admissions=hist[-12:]))
 time.sleep(3)
save(ctl/f'CONTROLLER_EXIT_{slot}.json',dict(time=time.time(),done=done,accepted=accepted))
