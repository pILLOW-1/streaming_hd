"""Bounded progress snapshot for owned pods; numeric metadata only."""
import json,time,concurrent.futures
from pathlib import Path
import operate as o
code=f'''import json,subprocess,time
from pathlib import Path
root=Path({o.REMOTE!r});out={{'time':time.time(),'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip(),'domains':{{}}}}
for d in ['Logic','Factuality']:
 base=root/d/'SimpleStreaming';profiles=[]
 for f in base.glob('layer_*/RESOURCE_PROFILE.json'):
  try:profiles.append(json.loads(f.read_text()))
  except (OSError,ValueError):pass
 done=list(base.glob('layer_*/DONE.json'))
 out['domains'][d]={{'done':len(done),'profiled_layers':len(profiles),'latest_epoch_seconds':sorted(profiles,key=lambda x:x['time'])[-1:]}}
 out['domains'][d]['test']=json.loads((base/'TEST_COMPLETE.json').read_text()) if (base/'TEST_COMPLETE.json').exists() else None
out['controllers']={{}}
for f in (root/'control').glob('LIVE_*.json'):
 try:
  v=json.loads(f.read_text());out['controllers'][f.stem]={{'age':time.time()-v['time'],'active':[a['domain']+':'+str(a['layer']) for a in v['active']],'RAM_GiB':v['RAM_used']/2**30,'GPU_free_MiB':v['GPU_free_MiB']}}
 except (OSError,ValueError):pass
out['failures']={{f.name:json.loads(f.read_text()) for f in (root/'control').glob('FAILED_?.json')}}
print(json.dumps(out))
'''
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 futures={i:pool.submit(o.r.python,i,code,45) for i in range(4) if (o.r.STATE/f'POD_{i}.json').exists() and not (o.r.STATE/f'STOP_{i}.json').exists()}
 result={str(i):{'GPU':'STOPPED'} for i in range(4) if (o.r.STATE/f'STOP_{i}.json').exists()}
 for i,f in futures.items():
  try:result[str(i)]=json.loads(f.result())
  except Exception as e:result[str(i)]={'error':str(e)}
(o.r.STATE/'LATEST_PROGRESS.json').write_text(json.dumps(result,indent=2)+'\n')
first=next((v for v in result.values() if 'domains' in v),{})
summary={'time':first.get('time'),'GPU':{k:v.get('GPU',v.get('error'))for k,v in result.items()},'domains':{k:{'done':v['done'],'profiled':v['profiled_layers'],'test':v['test']}for k,v in first.get('domains',{}).items()},'active':{k:len(v['active']) for k,v in first.get('controllers',{}).items()},'failures':first.get('failures',{})}
print(json.dumps(summary))
