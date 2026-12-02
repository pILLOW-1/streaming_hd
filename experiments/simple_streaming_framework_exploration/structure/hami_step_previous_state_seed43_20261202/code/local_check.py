from pathlib import Path
import json,sys,concurrent.futures
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
script=r'''from pathlib import Path
import json,time,subprocess
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');slot=SLOT;out={'time':time.time(),'slot':slot}
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()
live=root/'control'/('LIVE_'+str(slot)+'.json');x=json.loads(live.read_text())if live.exists()else{}
out['active']=x.get('active',[]);out['RAM_GiB']=round(x.get('RAM_used',0)/2**30,2);out['admission']=x.get('admission_peaks')
out['host_admission']=x.get('host_bank_admission_peaks');out['entries']=[]
for row in out['active']:
 p=root/row['domain']/'HaMIStepPreviousState'/f"layer_{row['layer']:02d}"/'WORKER_ENTRY.json'
 out['entries'].append(dict(domain=row['domain'],layer=row['layer'],entry=json.loads(p.read_text())['entry']if p.exists()else'worker.py'))
out['counts']={d:{a:len(list((root/d/a).glob('layer_*/DONE.json')))for a in ['HaMIStepPreviousState']}for d in ['Logic','Factuality']}
out['TEST']={d:{a:(root/d/a/'TEST_COMPLETE.json').exists()for a in ['HaMIStepPreviousState']}for d in ['Logic','Factuality']}
out['controller_complete']=(root/'control/COMPLETE_0.json').is_file()
out['profiles']=[]
for row in out['active']:
 for arm in ['HaMIStepPreviousState']:
  p=root/row['domain']/arm/f"layer_{row['layer']:02d}"/'RESOURCE_PROFILE.json'
  if p.exists():
   v=json.loads(p.read_text());out['profiles'].append({'domain':row['domain'],'layer':row['layer'],'arm':arm,'epoch':v['epoch'],'seconds':v['epoch_seconds'],'GPU_GiB':v['gpu_peak_bytes']/2**30,'RAM_GiB':v['host_peak_bytes']/2**30})
out['failures']={p.name:json.loads(p.read_text())for p in(root/'control').glob('FAILED_*.json')}
launch=json.loads((root/'control'/f'LAUNCH_{slot}.json').read_text());proc=Path('/proc')/str(launch['PID']);alive=proc.exists()and(proc/'stat').read_text().split()[2]!='Z';out['controller']=dict(PID=launch['PID'],alive=alive,entry=launch.get('entry','controller.py'))
if not alive and not(root/'control'/f'COMPLETE_{slot}.json').exists():out['failures']['CONTROL_EXIT']=out['controller']
if out['failures']:out['failure_logs']={p.name:p.read_text()[-1800:]for p in sorted((root/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime)[-3:]}
print(json.dumps(out))
'''
slots=sorted(int(p.stem.split('_')[-1])for p in r.STATE.glob('BOOT_[0-9].json'))
closed={x['slot']for x in json.loads((r.STATE/'PRE_CLOSED_PODS.json').read_text())}if(r.STATE/'PRE_CLOSED_PODS.json').exists()else set();slots=[i for i in slots if i not in closed]
with concurrent.futures.ThreadPoolExecutor(len(slots))as ex:
 for slot,result in zip(slots,ex.map(lambda i:r.python(i,script.replace('SLOT',str(i)),35),slots)):
  x=json.loads(result);(r.STATE/f'COMPACT_LATEST_{slot}.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
