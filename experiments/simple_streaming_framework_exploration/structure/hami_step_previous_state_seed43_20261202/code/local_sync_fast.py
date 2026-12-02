from pathlib import Path
import json,sys,hashlib,base64,subprocess
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,'tmp/autodl_control');import readout_cetus as c
commit=json.loads((root/'runtime/PUBLICATION_VERIFIED.json').read_text())['commit'];allowed={x['path']:x['SHA256']for x in json.loads(Path('experiments/simple_streaming_framework_exploration/structure/s_g1_poe_seed43_20261202/runtime/LOCAL_INDEX_SYNC.json').read_text())}
prior=root/'runtime/LOCAL_INDEX_SYNC.json'
if prior.exists():allowed.update({x['path']:x['SHA256']for x in json.loads(prior.read_text())})
script='''from pathlib import Path
import json,base64,hashlib,subprocess
root=Path('/shared/homes/u26487468/streaming_hd');out={}
for name in PATHS:
 raw=subprocess.check_output(['git','show',COMMIT+':'+name],cwd=root);out[name]=dict(SHA256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
print(json.dumps(out))
'''.replace('PATHS',repr(list(allowed))).replace('COMMIT',repr(commit))
p=subprocess.run(c.command('/usr/bin/python3.12 -I -S -','hpc-login02.hpc.uts.edu.au'),input=script,text=True,encoding='utf-8',capture_output=True,timeout=45);assert p.returncode==0,p.stderr[-1500:];rows=json.loads(p.stdout);receipt=[]
for name,pin in rows.items():
 p=Path(name);current=hashlib.sha256(p.read_bytes()).hexdigest()if p.exists()else None;assert current in [None,allowed[name],pin['SHA256']],('Preserve unique local edit',name,current)
 raw=base64.b64decode(pin['base64']);assert hashlib.sha256(raw).hexdigest()==pin['SHA256'];p.write_bytes(raw);receipt.append(dict(path=name,SHA256=pin['SHA256'],unique_local_edits_overwritten=False))
prior.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
