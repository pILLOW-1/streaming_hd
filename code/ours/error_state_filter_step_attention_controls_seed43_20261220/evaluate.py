from base import *
from events import Events,gate,block,F,prepare
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
if dom=='Science':
 import buffered_bf as fast_bf
 Inputs=fast_bf.enable()
 prepare=fast_bf.prepare
root=ROOT/dom;root.mkdir(exist_ok=True)
job=sys.argv[2]
lock=(root/(job+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
limit=m.rd(ROOT/'BUDGET.json')['deadline']-105
def note(**kw):
 kw.update(t=time.time(),domain=dom,peak=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(root/(job+'.status.json'),kw);print(json.dumps(kw),flush=True)
def validate(data,out,prob):
 with np.load(out,allow_pickle=False) as f:
  assert np.array_equal(f['position_id'],data.keys) and len(set(data.keys))==len(data.keys)
  assert np.array_equal(f['y'],data.y) and np.array_equal(f['c'],data.c)
  arr=f['probability']; assert np.allclose(arr,prob) and np.isfinite(arr).all() and arr.min()>=0 and np.allclose(arr.sum(1),1)
  result={};hist=[]
  for rec in data.records:
   ids=rec['retained_original_step_ids'];assert all(i<j for i,j in zip(ids,ids[1:]))
   hist.extend(np.maximum.accumulate([0]+list(rec['prefix_hallucination'][:-1])))
  assert np.array_equal(data.keys,[r['sample_id']+':'+str(i) for r in data.records for i in r['retained_original_step_ids']])
  h=np.asarray(hist,bool)
  for key,t,v in [('step',data.y,arr[:,0]),('prefix',data.c,arr[:,:2].sum(1))]:
   y=np.array(t,bool);a=y|~h;b=y|h;r=h[~y].mean()
   def auc(idx):return float(roc_auc_score(y[idx],v[idx]))
   overall,pre,post=auc(slice(None)),auc(a),auc(b)
   assert abs(overall-(1-r)*pre-r*post)<1e-10
   # Independent saved-score pair count including ties.
   neg=np.sort(v[~y]);pos=v[y]
   assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-overall)<1e-10
   A=data.y.astype(bool);B=data.c.astype(bool)&~A;C=~data.c.astype(bool)
   def pair(a,b):return float(roc_auc_score(a[a|b],v[a|b]))
   result[key]=dict(AC=pair(A,C),specific=pair(A,B) if key=='step' else pair(B,C),AUROC=overall,A_pre=pre,A_post=post,r=float(r))
  return result
m.setup();torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(False)
keys=cfg['variants']
def bounds(d):return np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in d.records])]
def index(ends,ids):return np.concatenate([np.arange(ends[i],ends[i+1])for i in ids])
from state_model import _NativeFilter
from sklearn.metrics import average_precision_score
def rank_task(y,x):
 return (float(roc_auc_score(y,x)),float(average_precision_score(y,x)),-float(log_loss(y,x,labels=[0,1])))
@torch.no_grad()
def read_logits(d,rows,net,other=None):
 net.eval()
 if other is not None:other.eval()
 vals=[]
 for ids,_ in batches(d.records,list(range(len(d.records)))):
  b=block(rows,ids)
  x=net.logits(b)
  if other is not None:x[:,1:]=other.logits(b)[:,1:]
  vals.append(x.cpu())
 return torch.cat(vals)
def combine(d,x):
 return probability_array(_NativeFilter.apply(x,np.diff(bounds(d)).tolist())[:,:2].numpy())
import gc
dep=int(job);assert dep==cfg['layers'][dom]
dr=root/job
def load(parts):
 note(stage='load',parts=parts)
 if dom=='Science':
  from pathlib import Path
  limits=[Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]
  cap=next((int(f.read_text()) for f in limits if f.exists() and f.read_text().strip().isdigit()),int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024)
  data=Inputs(dom,dep,parts,cap<43*1024**3)
 else:data=Inputs(dom,dep,parts)
 for part in parts:data.rows[part]=prepare(data.rows[part])
 return data
assert (dr/'frozen.json').exists() and (root/'result.json').exists()
limit=min(limit,int(sys.argv[3])-45)
best=m.rd(dr/'frozen.json');assert set(best)==set(keys)
va=m.Dataset(dom,'val')
results={}
for k,z in best.items():
 dst=dr/k
 assert m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
 with np.load(dst/'val.npz') as f:pr=f['probability']
 assert m.a2.rank(m.a2.val_stats(va,pr))==m.a2.rank(z['metrics'])
 results[k]=dict(val=validate(va,dst/'val.npz',pr),selection=z,domain=dom)
inp=load(['test']);te=inp.data['test']
assert not set(te.group)&(set(va.group)|set(m.Dataset(dom,'train').group))
for k in keys:
 dst=dr/k;out=dst/'test.npz'
 if not out.exists():
  net=Events(k).cuda()
  params=torch.load(dst/'best.pt',weights_only=True)
  net.load_state_dict(params['step']);other=None
  if best[k]['step_epoch']!=best[k]['prefix_epoch']:
   other=Events(k).cuda();other.load_state_dict(params['prefix'])
  if time.time()>limit:sys.exit(0)
  (dst/'TEST_STARTED').open('x').close()
  pr=combine(te,read_logits(te,inp.rows['test'],net,other))
  snap(out,position_id=te.keys,y=te.y,c=te.c,probability=pr)
 results[k].update(test_evaluations=1,test=validate(te,out,np.load(out)['probability']),positions=len(te.y),sha=m.sha(out),replay='waived')
 write(root/(k+'.json'),results[k])
write(root/'tested.json',results);note(stage='test_verified')
