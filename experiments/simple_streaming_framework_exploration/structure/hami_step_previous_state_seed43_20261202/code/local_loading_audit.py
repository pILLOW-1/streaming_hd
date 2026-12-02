from pathlib import Path
import sys,json
root=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(root/'code'));import runpod_control as r
script='''from pathlib import Path
import json,subprocess
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');live=json.loads((root/'control/LIVE_2.json').read_text());rows=[]
for x in live['active']:
 p=Path('/proc')/str(x['pid']);log=root/'logs'/f"{x['domain']}.L{x['layer']:02d}.slot2.log"
 if p.exists():rows.append(dict(**x,status=(p/'status').read_text().split('VmRSS:')[-1].splitlines()[0],wchan=(p/'wchan').read_text(),io=(p/'io').read_text(),stat=(p/'stat').read_text().split()[13:17],log=log.read_text()[-1200:]if log.exists()else None))
print(json.dumps(dict(RAM_used=live['RAM_used'],RAM_limit=live['RAM_limit'],rows=rows)))
''';v=json.loads(r.python(2,script,30));(root/'runtime/LOADING_AUDIT.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
