"""Human-approved two-card, fifteen-minute Science Prefix continuation."""
import control as c
import json,time,subprocess,sys,shutil,base64,concurrent.futures
from pathlib import Path

def main():
 rows=c.api.safe_pods(c.api.call(['pod','list','--all']))
 prior={json.loads(p.read_text()).get('id')for p in c.STATE.glob('POD_*.json')}
 assert not any(r['id']in prior for r in rows),'Old resources must be absent'
 archive=c.STATE/'round1';archive.mkdir(exist_ok=False)
 for f in c.STATE.iterdir():
  if f.is_file():shutil.copy2(f,archive/f.name)
 for slot in [0,1]:
  for prefix in ['POD','CLOSED','STAGED','STOPPED']:
   p=c.STATE/f'{prefix}_{slot}.json'
   if p.exists():p.unlink()
 start=time.time();c.write(c.STATE/'BUDGET.json',dict(started=start,deadline=start+900,max_cards=2,max_hourly_USD=1.78,max_total_USD=.45,volume='okw90e3tfg',hard_stop=True,authorization='Direct human: at most two GPUs,15min,Science Prefix unfinished candidates only'))
 log=(c.STATE/'ROUND2_GUARD.log').open('ab');p=subprocess.Popen([sys.executable,str(c.LOCAL/'control.py'),'guard'],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);c.write(c.STATE/'ROUND2_GUARD_PROCESS.json',dict(pid=p.pid,started=start))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:list(pool.map(c.create,[0,1]))
 print('CREATED_TWO_WITH_HARD_DEADLINE',flush=True)

if __name__=='__main__':main()
