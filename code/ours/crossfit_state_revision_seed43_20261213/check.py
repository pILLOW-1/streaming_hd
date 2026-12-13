import control as c,sys,json
from concurrent.futures import ThreadPoolExecutor
def check(i):
 if (c.STATE/f'CLOSED_{i}.json').exists():return
 d=['Science','Logic','Factuality'][i]
 v=c.command(i,f"""import json
from pathlib import Path
r=Path({c.RUN!r})
f=r/{d!r}/'SCREEN.json'
log=r/'logs/controller_{i}.log'
if not f.exists():print(log.read_text()[-260:] if log.exists() else 'boot')
else:print('READY'+f.read_text())""")
 if not v.startswith('READY'):print(i,v);return
 a=json.loads(v[5:]);assert len(a['val'])==6 and a['domain']==d and a['source']==c.read(c.STATE/'STAGE_VERIFIED.json')['files']['proto.py']
 c.write(c.STATE.parent/'result'/(d+'.json'),a)
 for key,vals in a['val'].items():
  print(d,key,[round(u-t,3) for u,t in zip(vals,a['base'])])
 c.close(i);print(d,'closed')
with ThreadPoolExecutor(3) as pool:list(pool.map(check,c.SLOTS))
if all((c.STATE/f'CLOSED_{i}.json').exists() for i in c.SLOTS):c.write(c.STATE/'ALL_ACCEPTED_AND_RETURNED.json',dict(screen_only=True))
