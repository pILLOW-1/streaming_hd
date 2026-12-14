from screen import *
import sys
cfg=json.loads(Path(__file__).with_name("config.json").read_bytes())
dest=Path(sys.argv[1])
for d in ['Math','Multi-hop']:
    f=dest.parent/'causal_covariance_filter_seed43_20261213/runtime/private'/(d+'.npz')
    o=analyze(f,d,cfg['pins'][d])
    (dest/'result'/(d+'.json')).write_text(json.dumps(o,indent=2))
    print(d,o['n'],np.round(np.array(list(o['prefix'].values()))[:,:3]-o['prefix']['WD'][:3],3))
