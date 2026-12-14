from retention import analyze
from pathlib import Path
import sys, json
cfg=json.loads(Path(__file__).with_name('config.json').read_bytes())
src,dst=map(Path,sys.argv[1:3])
dst.mkdir(exist_ok=True,parents=True)
for d,pin in cfg['pins'].items():
    o=analyze(src/(d+'.npz'),d,pin)
    if d in ['Science','Logic','Factuality']:
        o['rows']=[[round(v,8) for v in row] for row in o['rows']]
    (dst/(d+'.json')).write_text(json.dumps(o,indent=2))
