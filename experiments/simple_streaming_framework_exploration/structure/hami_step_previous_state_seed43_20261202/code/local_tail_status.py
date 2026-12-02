from pathlib import Path
import sys,json
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
script='''from pathlib import Path
import json
r=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');p=r/'reports/TAIL_CONTINUATION_STATUS.json';x=dict(status=json.loads(p.read_text())if p.exists()else None,driver_log=(r/'logs/tail_continuation_driver.log').read_text()[-1500:]);m=r/'Logic/HaMIStepPreviousState/layer_02/VECTORIZED_CONTINUATION.json'
if m.exists():x['migration']=json.loads(m.read_text())
launch=r/'control/LAUNCH_0.json';x['launch']=json.loads(launch.read_text());log=r/'logs/Logic.L02.full_state_continuation.log';x['fit_log']=log.read_text()[-1800:]if log.exists()else None
print(json.dumps(x))
''';v=json.loads(r.python(0,script,30));(root/'runtime/TAIL_CONTINUATION_STATUS.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
