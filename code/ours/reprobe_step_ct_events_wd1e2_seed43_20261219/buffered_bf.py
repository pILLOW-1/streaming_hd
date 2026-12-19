"""Bit-preserving retained BF16 reads and concurrent CPU prefix pooling."""
import torch,numpy as np,feature_inputs as fi,inspect
from pathlib import Path
import events
from concurrent.futures import ThreadPoolExecutor
def read_bf(path,offset,shape,layer,length):
 assert 1<=layer<=shape[0] and 0<length<=shape[1] and shape[2]==5120
 with Path(path).open('rb',buffering=0) as f:
  f.seek(offset+(layer-1)*shape[1]*10240)
  x=np.fromfile(f,dtype='<u2',count=length*5120)
  assert x.size==length*5120
  return x.reshape(-1,5120)
def pool(x,spans,origin,methods):
 assert all(0<=a-origin<b-origin<=len(x) for a,b in spans)
 z=torch.from_numpy(np.concatenate([x[a-origin:b-origin] for a,b in spans])).view(torch.bfloat16)
 assert torch.isfinite(z).all()
 return z,[b-a for a,b in spans]
def prefix_mean(x,ns):
 a=x.float().numpy()
 acc=np.zeros(5120,dtype=np.float64);den=0.;pos=0;out=[]
 for n in ns:
  decay=np.exp(-.003*n)
  v=np.exp(.003*(np.arange(n,dtype=np.float64)+1-n))
  acc=decay*acc+np.einsum('i,ij->j',v,a[pos:pos+n],dtype=np.float64)
  den=decay*den+v.sum()
  out.append(acc/den);pos+=n
 assert pos==len(a)
 return torch.from_numpy(np.stack(out).astype(np.float32))
import tempfile,shutil
def storage(n,buffered):
 if not buffered:return torch.empty((n,5120),dtype=torch.bfloat16)
 assert shutil.disk_usage('/tmp').free > n*10240+2**30
 with tempfile.TemporaryFile(dir='/tmp') as f:
  f.truncate(n*10240)
  buf=np.memmap(f,dtype=np.uint16,mode='r+',shape=(n,5120))
 return torch.from_numpy(buf).view(torch.bfloat16)
class Stream:
 def __init__(self,domain,layer,parts,buffered=False):
  self.data={p:fi.m.Dataset(domain,p) for p in parts}
  assert fi.m.sha(fi.HERE/'SPLIT.json')==fi.m.rd(fi.HERE/'config.json')['split_sha256']
  self.rows={};rec=[];idx={}
  for part,d in self.data.items():
   ns=[]
   for row in d.records:
    sid=row['sample_id'];ids=row['retained_original_step_ids']
    assert sid not in idx and all(len(row[key])==len(ids) and all(v in (0,1)for v in row[key]) for key in ('step_hallucination','prefix_hallucination'))
    idx[sid]=(part,len(ns),ids);rec.append(row)
    ns.append([b-a for a,b in fi.select_retained(row['all_spans'],ids)])
   tr=np.r_[0,np.cumsum(list(map(len,ns)))];lens=np.concatenate(ns);ends=np.r_[0,np.cumsum(lens)]
   assert len(lens)==len(d.y)
   self.rows[part]=(storage(int(ends[-1]),buffered),lens,ends,tr,torch.empty((len(lens),5120)))
  def put(sid,ids,val):
   part,j,ref=idx.pop(sid);z,lens,ends,tr,e=self.rows[part];x,ns=val
   a,b=tr[j:j+2];assert ref==ids and np.array_equal(ns,lens[a:b])
   z[ends[a]:ends[b]].copy_(x);e[a:b].copy_(prefix_mean(x,ns))
  self.proof=fi.science_pools(layer,rec,put)
  assert not idx
def prepare(rows,q=None):
 if isinstance(rows,tuple):
  z,lens,ends,tr,e=rows
  if len(z)<570000:z=z.cuda()
  return z,lens,ends,tr,e.cuda()
 return events.prepare(rows)
from feature_inputs import m,select_retained
pool_bf=pool
def science_pools(layer, records, put):
    read_visible=read_bf
    from source_cache import get_cache
    base = Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203')
    manifest = base / 'SCIENCE_MANIFEST.json'
    digest = m.sha(manifest)
    verified = get_cache(digest)
    close = m.rd(base / 'COPY_CLOSEOUT.json')
    assert close['status'] == 'COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
    pins = {r['sample_id']: r for r in m.rd(manifest)['files']}
    def read(row):
        sid = row['sample_id']
        pin = pins[sid]
        path = Path(close['destination']) / pin['relative_path']
        stat = path.stat()
        v = verified[sid]['verified']
        assert v['status'] == 'verified' and v['SHA256'] == pin['SHA256']
        assert [stat.st_size, stat.st_mtime_ns, stat.st_ino] == v['signature'][:3]
        assert row['native_input_SHA256'] == pin['native_input_SHA256']
        spans = select_retained(row['all_spans'], row['retained_original_step_ids'])
        data = read_visible(path, verified[sid]['data_offset'], pin['shape'], layer, spans[-1][1] - row['origin'])
        result = pool_bf(data, spans, row['origin'], None)
        return put(sid, row['retained_original_step_ids'], result)
    # Bound the number of pending host-side pools even if the first file is slow.
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0, len(records), 15):
            for unused in pool.map(read, records[start:start+15]):
                assert unused is None
    return [dict(manifest_sha256=digest, copy_sha256=m.sha(base / 'COPY_ACCEPTANCE.json'),
                 originals_retained=True)]


def enable():
 fi.science_pools=science_pools
 return Stream
def check():
 import tempfile
 torch.set_num_threads(1)
 x=torch.randn(34,5120).bfloat16()
 with tempfile.TemporaryDirectory()as td:
  path=Path(td)/'tiny';x.view(torch.uint16).numpy().tofile(path)
  from direct_io import read_visible
  spans=[(0,5),(9,13),(18,31)]
  a=fi.pools(read_visible(path,0,(1,34,5120),1,31),spans,0,None)
  b=pool(read_bf(path,0,(1,34,5120),1,31),spans,0,None)
  assert torch.equal(a[0],b[0]) and a[1]==b[1]
  assert torch.equal(events.prepare([a])[-1].cpu(),prefix_mean(*b))
 tmp=storage(34,True);tmp.copy_(x);assert torch.equal(tmp.clone(),x)
 enable();print('EXACT POOL PASS')
if __name__=='__main__':check()
