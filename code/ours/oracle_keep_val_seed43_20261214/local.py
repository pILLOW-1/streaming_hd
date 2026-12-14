from diagnose import *
import sys
src,dst=map(Path,sys.argv[1:])
for d,pin in json.loads(Path(__file__).with_name('wd.json').read_text()).items():
 f=(src/(d+'.npz')) if d in ['Math','Multi-hop'] else Path('tmp/claude_scratch/h3_preds')/(d+'.WD.val.npz')
 o=analyze(f,d,pin)
 print(d,o['counts']['post'],[(k,round(100*v[2],2))for k,v in o['scores'].items()])
 (dst/('wd_'+d+'.json')).write_text(json.dumps(o,indent=2))
