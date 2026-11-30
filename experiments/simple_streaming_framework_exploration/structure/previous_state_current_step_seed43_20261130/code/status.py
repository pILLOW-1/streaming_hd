"""Compact numeric snapshot; no sample or feature export."""
import json
import operate as o
o.both(f'''import json,subprocess,time,os
from pathlib import Path
root=Path({o.REMOTE!r});out={{'time':time.time()}}
out['GPU']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip()
out['controllers']={{}}
for f in sorted((root/'control').glob('LIVE_*.json')):
 d=json.loads(f.read_text());out['controllers'][f.name]={{k:d[k] for k in ['time','elapsed','completed','RAM_used','RAM_limit','GPU_free_MiB']}};out['controllers'][f.name]['active']=[a['domain']+':'+str(a['layer']) for a in d['active']]
out['domains']={{}}
for domain in ['Logic','Factuality']:
 base=root/domain/'SimpleStreaming';profiles=[]
 for f in base.glob('layer_*/RESOURCE_PROFILE.json'):
  d=json.loads(f.read_text());profiles.append(dict(layer=f.parent.name,**d))
 out['domains'][domain]={{'done':len(list(base.glob('layer_*/DONE.json'))),'profiles':len(profiles),'latest_profiles':sorted(profiles,key=lambda x:x['time'])[-1:],'test':json.loads((base/'TEST_COMPLETE.json').read_text()) if (base/'TEST_COMPLETE.json').exists() else None}}
out['current_failures']={{f.name:json.loads(f.read_text()) for f in (root/'control').glob('FAILED_?.json')}}
out['recent_logs']={{f.name:f.read_text()[-400:] for f in sorted((root/'logs').glob('*L*.log'),key=lambda x:x.stat().st_mtime)[-1:]}}
print(json.dumps(out))
''')
