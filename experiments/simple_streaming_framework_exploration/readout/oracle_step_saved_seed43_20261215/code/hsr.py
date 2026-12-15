import numpy as np,torch,hashlib,json,sys,os
from pathlib import Path
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def auc(y,s):
 a=np.sort(s[y]);b=s[~y]
 return 100*(1-(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/(2*len(a)))
def run(dom,folder,layer,ck,rows,out,testsha):
 out.mkdir(exist_ok=True,parents=True)
 fp=folder/'test.npz';best=folder/f'layer_{layer:02d}'/'best.pt'
 assert sha(fp)==testsha and sha(best)==ck
 with np.load(fp,allow_pickle=False) as f:
  ids,y,c,q,p=[f[k].reshape(-1) for k in ('position_id','y','c','step','prefix')]
 assert len(ids)==len(set(ids)) and (y<=c).all()
 saved=out/'events.npz'
 if not saved.exists():
  sd=torch.load(best,map_location='cpu',weights_only=True)
  names=['step','recovery','reentry']
  w=torch.cat([sd[k+'.weight'] for k in names]);b=torch.cat([sd[k+'.bias'] for k in names])
  with torch.no_grad():
   data=[]
   for x in rows:
    assert x.device.type=='cpu' or x.device.type=='cuda'
    data.append(torch.sigmoid(torch.nn.functional.linear(x.float(),w.to(x.device),b.to(x.device)).double()).cpu())
   v=torch.cat(data).numpy()
  assert v.shape==(len(ids),3) and np.isfinite(v).all()
  np.savez_compressed(saved,position_id=ids,prob=v,ck=ck)
 with np.load(saved) as z:
  assert np.array_equal(z['position_id'],ids) and z['ck']==ck
  q1,r,e=z['prob'].T
 o=np.zeros(len(y));ref=o.copy();hist=np.zeros(len(y),bool);t0=None;groups=set()
 for i,k in enumerate(ids):
  t,j=k.rsplit(':',1)
  if t!=t0:
   assert t not in groups
   groups.add(t);t0=t;last=-1;h=False;u=v=a=b=0.
  assert int(j)>last;last=int(j)
  hist[i]=h;h=h or bool(c[i])
  u,v=q[i]+(1-q[i])*(u*(1-r[i])+v*e[i]),(1-q[i])*(u*r[i]+v*(1-e[i]))
  a,b=y[i]+(1-y[i])*(a*(1-r[i])+b*e[i]),(1-y[i])*(a*r[i]+b*(1-e[i]))
  o[i]=a;ref[i]=u
 err=[float(np.max(abs(x-z))) for x,z in [(q1,q),(ref,p)]]
 print(dom,err,flush=True)
 assert max(err)<.001
 def metrics(s):return [auc(c[m]==1,s[m]) for m in [np.ones_like(hist),~hist|(c==1),hist|(c==1)]]
 result=dict(domain=dom,layer=layer,n=len(y),trajectories=len(groups),sha=sha(saved),testsha=testsha,checkpoint=ck,error=err,baseline=metrics(p),oracle=metrics(o),reconstructed=metrics(ref),step=auc(y==1,q))
 assert max(abs(x-z)for x,z in zip(result['baseline'],result['reconstructed']))<.02
 (out/'result.json').write_text(json.dumps(result))
 print(json.dumps(result),flush=True)
root=Path('/workspace/qwen_relation/results')
out=root/'oracle_step_saved_seed43_20261215'
cfg=read(Path(__file__).parent/'config.json')
dom=sys.argv[1];layer=cfg['layers'][dom]
ck,_,testsha=cfg['wd_pins'][dom]
folder=Path(cfg['wd_run'])/dom/'CurrentStepFilterWD1e2'
remote=Path('/workspace/streaming_hd/ours/last_decisive_event_seed43_20261214')
sys.path.insert(0,str(remote));os.chdir(remote)
from feature_inputs import Inputs,m
import source_cache
m.setup()
torch.use_deterministic_algorithms(False)
if dom=='Science':
 source_cache.ROOT=out
 (out/'control').mkdir(exist_ok=True)
 source_cache.build(0)
inp=Inputs(dom,layer,['test'])
d=inp.data['test']
with np.load(folder/'test.npz') as f:
 assert np.array_equal(f['position_id'],d.keys) and np.array_equal(f['y'],d.y) and np.array_equal(f['c'],d.c)
print(dom,'loaded',len(d.y),flush=True)
def pooled():
 for rec,(bank,sizes) in zip(d.records,inp.rows['test']):
  ids=rec['retained_original_step_ids']
  assert sorted(set(ids))==list(ids) and len(ids)==len(sizes) and len(bank)==sum(sizes)
  x=torch.from_numpy(np.array(bank,copy=True).view(np.int16)).cuda().view(torch.bfloat16).float()
  lens=torch.tensor(list(map(int,sizes)),device='cuda')
  seg=torch.repeat_interleave(torch.arange(len(ids),device='cuda'),lens,output_size=len(x))
  off=torch.arange(len(x),device='cuda')-(lens.cumsum(0)-lens)[seg]
  w=(3*off/(lens[seg]-1).clamp_min(1)).exp()
  w/=torch.segment_reduce(w,'sum',lengths=lens)[seg]
  yield torch.segment_reduce(x*w[:,None],'sum',lengths=lens)
run(dom,folder,layer,ck,pooled(),out/dom,testsha)
