import json,sys
from pathlib import Path
import sparse
sparse.cfg=json.loads(Path(__file__).with_name('config.json').read_bytes())
for domain,layer in sparse.cfg['layers'].items():
    f=Path(sys.argv[1])/sparse.cfg['base']/domain/'CurrentStepFilterWD1e2'/f'layer_{layer:02d}'/'val.npz'
    print(json.dumps(sparse.analyze(f,domain,sparse.cfg['pins'][domain]),allow_nan=False))
