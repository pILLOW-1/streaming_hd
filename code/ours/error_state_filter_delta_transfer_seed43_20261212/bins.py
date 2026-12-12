from worker import *
import feature_inputs as fi
from concurrent.futures import ThreadPoolExecutor
def views(x,spans,origin,methods):
    vs=[]
    for a,b in spans:
        z=x[a-origin:b-origin]
        assert 0<=a-origin<b-origin<=len(x)
        edges=np.linspace(0,len(z),9).astype(int)
        vs.append(np.stack([z[i:max(i+1,j)].mean(0) for i,j in zip(edges[:-1],edges[1:])]).astype(np.float16))
    return dict(step_exp=np.stack(vs))
def extract(domain,l):
    data={k:m.Dataset(domain,k) for k in ('train','val')}
    rows=[r for x in data.values() for r in x.records]
    wanted={r['sample_id']:r for r in rows}
    places={}
    files={}
    for k,item in data.items():
        f=L/f'bins_{domain}_{l}_{k}.npy'
        files[k]=np.lib.format.open_memmap(f,mode='w+',shape=(len(item.y),8,5120),dtype=np.float16)
        i=0
        for r in item.records:
            n=len(r['retained_original_step_ids'])
            places[r['sample_id']]=k,slice(i,i+n)
            i+=n
        assert i==len(item.y)
    def put(sid,ids,v):
        assert ids==wanted[sid]['retained_original_step_ids'] and v.shape==(len(ids),8,5120) and np.isfinite(v).all()
        k,sl=places.pop(sid)
        files[k][sl]=v
    proof=fi.science_pools(l,rows,put) if domain=='Science' else fi.original_pools(domain,l,wanted,put)
    assert not places
    for k,v in files.items():
        v.flush()
        f=Path(v.filename)
        (R/'reports'/(f.stem+'.json')).write_text(json.dumps(dict(sha=m.sha(f),sources=proof)))
    print(domain,'views ready',flush=True)
init()
fi.cached_history=lambda *a:None
fi.pools=views
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(lambda d:extract(d,47),D))
