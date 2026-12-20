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
def fit(dep,inp,Q):
 dr=root/str(dep);dr.mkdir(exist_ok=True);path=dr/'resume.pt'
 tr,va=inp.data['train'],inp.data['val']
 ends=bounds(tr)
 Y=torch.as_tensor(tr.y,device='cuda',dtype=torch.double);C=torch.as_tensor(tr.c,device='cuda',dtype=torch.double)
 nets={};opt={};best={};frozen={};epoch=1;pos=0;order=None
 for k in keys:
  torch.manual_seed(42);nets[k]=Events(k).cuda()
  net=nets[k]
  opt[k]=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01,fused=True)
 rng=np.random.default_rng(42)
 def save():
  m.atomic_torch(path,dict(models={k:n.state_dict()for k,n in nets.items()},optim={k:o.state_dict()for k,o in opt.items()},best=best,frozen=frozen,epoch=epoch,pos=pos,order=order,rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),proof=inp.proof))
 if path.exists():
  s=torch.load(path,map_location='cpu',weights_only=False)
  assert s['proof']==inp.proof
  for k in keys:nets[k].load_state_dict(s['models'][k]);opt[k].load_state_dict(s['optim'][k])
  best,frozen,epoch,pos,order=[s[x]for x in 'best frozen epoch pos order'.split()]
  rng.bit_generator.state=s['rng'];torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'])
 last=time.time()
 while len(frozen)<len(keys):
  active=[k for k in keys if k not in frozen];start=time.time()
  if order is None:order=rng.permutation(len(tr.records)).tolist()
  for ids,end in batches(tr.records,order,pos):
   if time.time()>limit:save();note(stage='paused',dep=dep,epoch=epoch,pos=pos);sys.exit(0)
   ix=index(ends,ids);b=block(inp.rows['train'],ids)
   paired=torch.cuda.get_rng_state()
   for k in active:
    torch.cuda.set_rng_state(paired)
    net=nets[k].train();opt[k].zero_grad(set_to_none=True)
    scores,ls=net(b,Y[ix]);loss=ls+F.binary_cross_entropy(scores[:,1],C[ix])
    assert torch.isfinite(loss);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    opt[k].step()
   pos=end
   if time.time()-last>55:save();note(stage='train',dep=dep,epoch=epoch,pos=pos,total=len(order));last=time.time()
  for k in active:
   x=read_logits(va,inp.rows['val'],nets[k])
   pr=combine(va,x)
   dst=dr/k;dst.mkdir(exist_ok=True)
   metrics=m.a2.val_stats(va,pr);key=m.a2.rank(metrics)
   if k not in best or key>best[k]['key']:
    best[k]=dict(key=key,epoch=epoch,params={n:a.detach().cpu().clone() for n,a in nets[k].state_dict().items()},logits=x,metrics=metrics)
   z=best[k]
   if epoch>=100 or epoch-z['epoch']>=10:
    m.atomic_torch(dst/'best.pt',{'step':z['params']})
    snap(dst/'val.npz',probability=combine(va,z['logits']),position_id=va.keys,y=va.y,c=va.c)
    frozen[k]=dict(layer=dep,step_epoch=z['epoch'],prefix_epoch=z['epoch'],metrics=z['metrics'],sha=m.sha(dst/'best.pt'),valsha=m.sha(dst/'val.npz'),trained_epochs=epoch)
  note(stage='val',dep=dep,epoch=epoch,seconds=time.time()-start,best={a:best[a]['epoch'] for a in keys},frozen=list(frozen))
  epoch+=1;order=None;pos=0
  save();last=time.time()
 write(dr/'frozen.json',frozen);return frozen

import gc
dep=int(job);assert dep==cfg['layers'][dom]
dr=root/job
def learn_weights(data,rows):
 v,tr,e=rows
 assert np.array_equal(tr,bounds(data))
 if (root/'weights.json').exists():return
 y=torch.as_tensor(data.y,device='cuda',dtype=torch.float32)
 nf=len(data.records)
 folds=np.array_split(np.random.default_rng(42).permutation(nf),5)
 scores=np.full((len(y),8),np.nan)
 epochs=[]
 def train_head(ids,valid=None,count=100):
  torch.manual_seed(42)
  net=torch.nn.Linear(5120,1,device='cpu').cuda()
  opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01,fused=True)
  rng=np.random.default_rng(42)
  best=None;at=0
  for ep in range(1,count+1):
   for batch,_ in batches(data.records,rng.permutation(ids).tolist()):
    ix=index(tr,batch)
    opt.zero_grad(set_to_none=True)
    loss=F.binary_cross_entropy_with_logits(net(e[ix]).flatten(),y[ix])
    loss.backward();opt.step()
   if valid is not None:
    with torch.no_grad():
     score=net(e[valid]).flatten().double().sigmoid().cpu().numpy()
    rank=rank_task(np.asarray(data.y)[valid],score)
    if best is None or rank>best:best=rank;at=ep
    if ep-at>=10:break
  return net,at
 for f,held in enumerate(folds):
  path=root/f'fold{f}.npz'
  ids=np.concatenate([folds[j] for j in range(5) if j!=f])
  assert not set(held)&set(ids) and len(ids)+len(held)==nf
  ix=index(tr,held)
  assert np.isnan(scores[ix]).all()
  if not path.exists():
   cut=max(1,len(ids)//10)
   _,at=train_head(ids[cut:],index(tr,ids[:cut]))
   net,_=train_head(ids,count=at)
   with torch.no_grad():
    vals=torch.cat([net(v[j].cuda()).squeeze(-1).double().cpu() for j in np.array_split(ix,1+len(ix)//256)]).numpy()
   snap(path,ix=ix,values=vals,epoch=at)
  with np.load(path) as fdata:
   assert np.array_equal(ix,fdata['ix'])
   scores[ix]=fdata['values'];epochs.append(int(fdata['epoch']))
  note(stage='oof',fold=f+1,epochs=epochs)
  if time.time()>limit:sys.exit(0)
 assert np.isfinite(scores).all()
 pos=scores[np.asarray(data.y)==1];neg=scores[np.asarray(data.y)==0]
 delta=pos.mean(0)-neg.mean(0)
 cov=np.cov(pos.T)+np.cov(neg.T)
 ridge=.01*np.trace(cov)/8
 reg=cov+ridge*np.eye(8)
 raw={'E1':delta,'E2':delta/np.diag(reg),'E3':np.linalg.solve(reg,delta)}
 w={k:(a/np.linalg.norm(a)).tolist() for k,a in raw.items()}
 assert all(np.isclose(np.linalg.norm(a),1) for a in w.values())
 write(root/'weights.json',dict(weights=w,epochs=epochs,positive=len(pos),negative=len(neg),ridge=ridge,delta=delta.tolist(),cov=cov.tolist()))
def load(parts):
 note(stage='load',parts=parts)
 if dom=='Science':
  from pathlib import Path
  limits=[Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]
  cap=next((int(f.read_text()) for f in limits if f.exists() and f.read_text().strip().isdigit()),int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024)
  data=Inputs(dom,dep,parts,cap<43*1024**3)
 else:data=Inputs(dom,dep,parts)
 from events import bins
 for part in parts:
  data.rows[part]=bins(prepare(data.rows[part]))
  if part=='train':learn_weights(data.data[part],data.rows[part])
  weights=m.rd(root/'weights.json')['weights']
  v,tr,e=data.rows[part]
  pooled={k:torch.empty_like(e) for k in keys}
  for i in range(0,len(v),512):
   token_bins=v[i:i+512].cuda()
   for k in keys:pooled[k][i:i+512]=torch.einsum('bkd,k->bd',token_bins,token_bins.new_tensor(weights[k]))
  data.rows[part]=pooled,tr,e
  del v
  torch.cuda.empty_cache()
 return data
if not (dr/'frozen.json').exists():
 inp=load(['train','val'])
 assert not set(inp.data['train'].group)&set(inp.data['val'].group)
 write(root/'proof.json',inp.proof)
 fit(dep,inp,None)
 del inp;gc.collect();torch.cuda.empty_cache()
best=m.rd(dr/'frozen.json');assert set(best)==set(keys)
va=m.Dataset(dom,'val')
results={}
for k,z in best.items():
 dst=dr/k
 assert m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
 with np.load(dst/'val.npz') as f:pr=f['probability']
 assert m.a2.rank(m.a2.val_stats(va,pr))==m.a2.rank(z['metrics'])
 results[k]=dict(pool=m.rd(root/'weights.json')['weights'][k],fold_epochs=m.rd(root/'weights.json')['epochs'],val=validate(va,dst/'val.npz',pr),selection=z,domain=dom)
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
