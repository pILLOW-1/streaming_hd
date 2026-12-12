from pathlib import Path
import os,json,hashlib,sys,socket
import torch,numpy as np
P=Path('/shared/homes/u26487468/agent_uncertainty_quantification')
B=P/'workspaces/streaming_hd/ours/error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209/code'
R=P/'experiments/streaming_hd/runs/error_state_filter_within_step_dynamics_seed43_20261213/checkpoints'
sys.path.append(str(B))
from deployment import bootstrap
_,m=bootstrap(B)
rd=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=rd(B/'config.json')
def init():
 m.setup()
 assert sha(B/'SPLIT.json')==cfg['split_SHA256']
class Inputs:
 def __init__(self,dom,layer,parts):
    v=rd(cfg['source_bindings'])[dom][str(layer)]
    for k in ['acceptance','plan','source_index']:assert sha(v[k])==v[k+'_SHA256']
    a=rd(v['acceptance']);idx=rd(v['source_index'])['rows']
    assert a['host']==socket.gethostname().split('.')[0] and a['split_SHA256']==cfg['split_SHA256']
    assert a['status']=='INDEPENDENT_CPU_NATIVE_SOURCE_ACCEPTED_NOT_DETECTOR_RESULT'
    plan={r['sample_id']:r for r in rd(v['plan'])['domains'][dom]['rows']}
    self.data={k:m.Dataset(dom,k) for k in parts}
    self.rows={};count=0;digest=hashlib.sha256()
    path=Path('retained.bin')
    prior=R.parent.parent/'error_state_filter_factorized_persistence_seed43_20261212'/'reports'/(dom+'.source.json')
    reuse=prior.exists()
    if reuse:
        prev=rd(prior)[0]
        path=Path(prev['copy'])
        assert prev['host']==a['host'] and prev['source']==v and path.name=='retained.bin'
    with (open(os.devnull,'wb') if reuse else path.open('xb')) as out:
     for part,data in self.data.items():
        self.rows[part]=[]
        for row in data.records:
            sid=row['sample_id'];src=plan[sid];pin=idx[sid]['files']['native'];p=Path(pin['path'])
            proof=a['proof'][sid];sig=proof['verified_file_signatures']['native']
            def check():
                st=p.stat()
                assert [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]==sig
            check()
            assert proof['files']['native']['SHA256']==pin['SHA256'] and src['retained_original_step_ids']==row['retained_original_step_ids']
            ar=np.load(p,mmap_mode='r',allow_pickle=False);li=idx[sid]['layers'].index(layer)
            assert ar.shape==(len(idx[sid]['layers']),src['end']-src['origin'],5120) and ar.dtype==np.dtype('<u2')
            start=count;sizes=[]
            for j in row['retained_original_step_ids']:
                lo,hi=[v-src['origin'] for v in src['all_spans'][j]]
                assert 0<=lo<hi<=ar.shape[1]
                piece=memoryview(ar[li,lo:hi]).cast('B')
                out.write(piece);digest.update(piece);del piece
                sizes.append(hi-lo);count+=hi-lo
            ar._mmap.close();check()
            self.rows[part].append((start,count,sizes))
    assert path.stat().st_size==count*10240
    g=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):g.update(block)
    assert g.digest()==digest.digest()
    if reuse:assert prev['sha256']==g.hexdigest()
    bank=np.memmap(path,mode='r',dtype='<u2',shape=(count,5120))
    self.rows={k:[(bank[x:y],lens) for x,y,lens in rows] for k,rows in self.rows.items()}
    self.proof=[dict(retained_tokens=count,sha256=g.hexdigest(),host=a['host'],source=v,copy=str(path.resolve()),consumer=R.parent.name)]
    (R.parent/'reports'/(dom+'.source.json')).write_text(json.dumps(self.proof))
