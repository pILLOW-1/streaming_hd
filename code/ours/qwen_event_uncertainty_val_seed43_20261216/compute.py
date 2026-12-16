import os,hashlib,sys,json,socket,time,tempfile
from pathlib import Path as P
import numpy as np,torch
from safetensors import safe_open
import pyarrow.parquet as pq
dom=sys.argv[1];run=P(sys.argv[2]);meta=json.load(open(run/'reports'/('source_'+dom+'.json')))
assert socket.gethostname().split('.')[0]==meta['host']
torch.set_num_threads(int(os.environ['NCPU']))
def sha(f):
 with open(f,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def put(f,x):
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(x));tmp.replace(f)
def get(k):
 with safe_open(str(model/wm[k]),framework='pt') as h:return h.get_tensor(k).float()
model=P(meta['model']);wm=json.load(open(model/'model.safetensors.index.json'))['weight_map']
assert sha(meta['index'])==meta['index_sha'] and sha(meta['plan'])==meta['plan_sha']
idx=json.load(open(meta['index']))['rows']
pl=json.load(open(meta['plan']));plan={v['sample_id']:v for v in pl['domains'][dom]['rows']}
val=pq.read_table(meta['data'],columns='sample_id input_ids step_token_spans retained_original_step_ids reasoning_start_token step_hallucination prefix_hallucination model_revision'.split(),use_threads=False).to_pylist()
assert len(val)==len({x['sample_id'] for x in val})==meta['n']
base=P(meta['native'])/dom
want={x['sample_id'] for x in val}
native={}
for part in ['val','train','test']:
 with open(base/(part+'.native.jsonl')) as src:
  for l in src:
   sid=l.split('"sample_id"')
   if len(sid)>1 and not any(k in sid[1][:90] for k in want):continue
   v=json.loads(l)
   if v['sample_id'] in want:native[v['sample_id']]=v['input_ids']
assert want==native.keys(),(len(want),len(native))
dst=run/'features'/dom;dst.mkdir(parents=True,exist_ok=True)
rec=run/'reports'/(dom+'.progress.json')
stats={'domain':dom,'total':len(val),'completed':0,'tokens':0,'PBS':os.environ['PBS_JOBID'],'t0':time.time()}
put(rec,stats)
W=get('lm_head.weight')
def project(h,t):
 lp=torch.log_softmax(h@W.T,-1)
 return torch.stack([-(lp.exp()*lp).sum(-1),-lp.gather(1,t[:,None]).flatten()],1)
for x in val:
 sid=x['sample_id'];i=idx[sid];f=i['files']['native'];p=plan[sid]
 a,b=i['native_span'];ids=x['retained_original_step_ids'];sp=json.loads(p['all_spans']) if isinstance(p['all_spans'],str) else p['all_spans']
 assert x['model_revision']==pl['model_revision'] and i['native_input_SHA256']==p['native_input_SHA256']
 assert p['origin']==a==x['reasoning_start_token'] and p['end']==b and ids==sorted(set(ids))
 assert all(a<=sp[j][0]<sp[j][1]<=b for j in ids)
 assert len(native[sid])>=b and x['input_ids'][:a]==native[sid][:a]; x['input_ids']=native[sid]
 dest=dst/(sid+'.npz')
 if not dest.exists():
  path=P(f['path']);assert path.stat().st_size==f['bytes'] and sha(path)==f['SHA256']
  arr=np.load(path,mmap_mode='r',allow_pickle=False)
  assert arr.shape==(len(i['layers']),b-a,5120) and arr.dtype==np.dtype('<u2')
  L=i['layers'].index(64)
  mat=torch.from_numpy((arr[L].astype(np.uint32)<<16).view(np.float32))
  targets=torch.tensor(x['input_ids'][a:b])
  pos=np.concatenate([np.arange(max(sp[j][0]-a,1),sp[j][1]-a) for j in ids])
  assert np.all(np.diff(pos)>0) and pos.max()<len(mat)
  if 'alignment' not in stats:
   ii=pos[:256];ii=ii[ii+1<len(mat)]
   z=torch.log_softmax(mat[ii-1]@W.T,-1)
   v=[float(-z.gather(1,targets[ii+k,None]).mean()) for k in [-1,0,1]]
   assert v[1]<min(v[0],v[2]),v
   stats['alignment']=v;put(rec,stats)
  out=np.full((len(mat),2),np.nan,np.float32)
  for k in range(0,len(pos),256):
   ix=pos[k:k+256];out[ix]=project(mat[ix-1],targets[ix]).numpy()
  assert np.isfinite(out[pos]).all()
  tmp=dest.with_suffix('.tmp')
  with tmp.open('wb') as h:np.savez(h,original=ids,span=np.array(sp)[ids]-a,values=out,y=x['step_hallucination'],c=x['prefix_hallucination'])
  tmp.replace(dest)
 with np.load(dest) as z:
  assert np.array_equal(z['original'],ids) and np.array_equal(z['span'],np.array(sp)[ids]-a)
  stats['tokens']+=int(np.isfinite(z['values'][:,0]).sum())
 stats['completed']+=1;stats['updated']=time.time();put(rec,stats)
stats['status']='DONE';put(rec,stats)
