"""Local control for the human-authorized two-domain RunPod ablation."""
import json, sys, datetime, subprocess, base64, os
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'MEMORY.md').is_file())/'tmp/autodl_control'))
import runpod_local_cli as api
ROOT=Path(__file__).resolve().parent.parent
WORKSPACE=next(p for p in ROOT.parents if (p/'MEMORY.md').is_file())
STATE=ROOT/'runtime'
STATE.mkdir(exist_ok=True)
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def create(slot):
    name=f'hami-state-20261202-{slot}'
    p=STATE/f'POD_{slot}.json'
    matches=[x for x in api.safe_pods(api.call(['pod','list'])) if x.get('name')==name]
    if p.exists() and 'unknown flag: --stop-after' in p.read_text():
        p.rename(p.with_name(p.stem+'.cli_flag_rejected.json'))
    if p.exists() and not matches:
        failed=json.loads(p.read_text())
        if failed.get('status')=='FAILED_OR_UNCERTAIN' and any(t in failed.get('error','')for t in ['no longer any instances available','does not have the resources']):
            p.rename(p.with_name(p.stem+'.unavailable.'+datetime.datetime.now().strftime('%H%M%S%f')+'.json'))
    if matches or p.exists():
        print(json.dumps({'existing':matches,'receipt':str(p)}));return
    save(p,{'status':'SUBMITTING_NO_BLIND_RETRY','name':name})
    pub=(WORKSPACE/'tmp/autodl_control/runpod_a100_ssh/id_ed25519.pub').read_text().strip()
    try:
        gpu=os.environ.get('PREFIX_ADAPTER_GPU','NVIDIA L4');assert gpu in ['NVIDIA L4','NVIDIA RTX PRO 4500 Blackwell','NVIDIA GeForce RTX 4090']
        v=api.call(['pod','create','--name',name,'--image','runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404','--gpu-id',gpu,'--gpu-count','1','--cloud-type','SECURE','--data-center-ids','EU-RO-1','--network-volume-id','fcsu28qkr3','--volume-mount-path','/workspace','--container-disk-in-gb','20','--ports','22/tcp','--env',json.dumps({'PUBLIC_KEY':pub})],timeout=85)
        assert v.get('costPerHr',0)<=.89,'Price exceeds approved per-card ceiling'
        safe={k:v.get(k) for k in ['id','name','desiredStatus','costPerHr','networkVolumeId','ssh','memoryInGb','vcpuCount']}
        save(p,dict(status='CREATED',**safe));print(json.dumps(safe))
    except Exception as e:
        save(p,{'status':'FAILED_OR_UNCERTAIN','name':name,'error':str(e)[:1600]});raise
def pod(slot):return json.loads((STATE/f'POD_{slot}.json').read_text())['id']
def boot(slot):
    p=api.call(['pod','get',pod(slot)])
    if not p.get('ssh'):print(json.dumps({'status':'BOOTING','id':pod(slot)}));return
    code="""import os,json,subprocess
from pathlib import Path
print(json.dumps(dict(pod=os.environ.get('RUNPOD_POD_ID'),host_key=Path('/etc/ssh/ssh_host_ed25519_key.pub').read_text().strip(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True),paths=[str(x) for x in Path('/workspace/qwen_relation/results').iterdir() if x.is_dir()],memory=next((x.read_text().strip() for x in [Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')] if x.exists()),'unknown'),cpu=next((x.read_text().strip() for x in [Path('/sys/fs/cgroup/cpu.max'),Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')] if x.exists()),'unknown'))))"""
    v=api.rest('POST','/v2/pods/'+pod(slot)+'/exec',{'command':['python3','-c',code],'timeoutSeconds':25})
    assert v.get('exitCode')==0,v
    info=json.loads(v['stdout']);assert info['pod']==pod(slot)
    info['ssh']=p['ssh'];info['networkVolumeId']=p.get('networkVolumeId') or p.get('networkVolume',{}).get('id');assert info['networkVolumeId']=='fcsu28qkr3'
    save(STATE/f'BOOT_{slot}.json',info);print(json.dumps(info))
def command(slot,remote):
    d=json.loads((STATE/f'BOOT_{slot}.json').read_text());h=d['ssh']['ip'];port=d['ssh']['port']
    kh=STATE/f'known_hosts_{slot}';line=f'[{h}]:{port} '+' '.join(d['host_key'].split()[:2])+'\n'
    if kh.exists():assert kh.read_text()==line
    else:kh.write_text(line)
    return ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(kh),'-i',str(WORKSPACE/'tmp/autodl_control/runpod_a100_ssh/id_ed25519'),'-p',str(port),'root@'+h,remote]
def python(slot,code,timeout=60):
    r=subprocess.run(command(slot,'python3 -'),input=code,text=True,capture_output=True,timeout=timeout)
    if r.returncode:raise RuntimeError(r.stdout[-10000:]+'\n'+r.stderr[-2500:])
    return r.stdout
if __name__=='__main__':
    action,slot=sys.argv[1],int(sys.argv[2])
    if action=='create':create(slot)
    elif action=='boot':boot(slot)
