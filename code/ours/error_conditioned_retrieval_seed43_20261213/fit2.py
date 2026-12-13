from base import *
from ecr_model import Model,check,block
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1];layer=cfg['layers'][dom]
root=ROOT/dom;root.mkdir(exist_ok=True)
lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
limit=m.rd(ROOT/'BUDGET.json')['deadline']-105
def note(**kw):
 kw.update(t=time.time(),domain=dom,peak=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(root/'status.json',kw);print(json.dumps(kw),flush=True)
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
   result[key]=dict(AUROC=overall,A_pre=pre,A_post=post,r=float(r))
  return result
def evaluate(part,inputs,which):
 d=inputs.data[part];res={k:[]for k in which}
 with torch.no_grad():
  for ids,_ in batches(d.records,list(range(len(d.records)))):
   batch=block(inputs.rows[part],ids)
   for k in which:res[k].append(nets[k].eval().run(batch)[0][:,:2].cpu().numpy())
 return {k:probability_array(np.concatenate(v))for k,v in res.items()}
m.setup();check()
torch.use_deterministic_algorithms(False) # GPU segment sums and indexed attention gradients
if dom=='Science':
 import source_cache
 source_cache.build(0)
note(stage='load')
inputs=Inputs(dom,layer,['train','val','test'])
write(root/'inputs.json',inputs.proof)
tr,va,te=[inputs.data[k]for k in ('train','val','test')]
assert not (set(tr.group)&set(va.group) or set(tr.group)&set(te.group) or set(va.group)&set(te.group))
sizes=[len(r['retained_original_step_ids']) for r in tr.records]
ends=np.r_[0,np.cumsum(sizes)]
Y=torch.as_tensor(tr.y,device='cuda',dtype=torch.float);C=torch.as_tensor(tr.c,device='cuda',dtype=torch.float)
mask=np.zeros(len(tr.y),bool)
for i,j in zip(ends,ends[1:]):mask[i+1:j]=(tr.c[i:j-1]==1)&(tr.c[i+1:j]==0)&(tr.y[i+1:j]==0)
keys=cfg['variants'];nets={};opt={}
for k in keys:
 torch.manual_seed(42);nets[k]=Model(int(k[-1])).cuda()
 opt[k]=torch.optim.Adam(nets[k].parameters(),lr=.001,weight_decay=.01)
rng=np.random.default_rng(42);path=root/'resume.pt'
best={};frozen={};epoch=1;pos=0;order=None;donor=None;used=0
def save():
 m.atomic_torch(path,dict(models={k:n.state_dict()for k,n in nets.items()},optim={k:o.state_dict()for k,o in opt.items()},best=best,frozen=frozen,epoch=epoch,pos=pos,order=order,used=used,donor=donor,rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),proof=inputs.proof))
if path.exists():
 s=torch.load(path,map_location='cpu',weights_only=False)
 assert s['proof']==inputs.proof
 for k in keys:nets[k].load_state_dict(s['models'][k]);opt[k].load_state_dict(s['optim'][k])
 best,frozen,epoch,pos,order,used,donor=[s[x]for x in 'best frozen epoch pos order used donor'.split()]
 rng.bit_generator.state=s['rng'];torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'])
save();last=time.time();note(stage='training',epoch=epoch,steps=len(tr.y))
while len(frozen)<4:
 active=[k for k in keys if k not in frozen];start=time.time()
 if order is None:order=rng.permutation(len(sizes)).tolist();donor=None;used=0
 for ids,end in batches(tr.records,order,pos):
  if time.time()>limit:save();note(stage='saved',epoch=epoch,pos=pos);sys.exit(0)
  arr=np.concatenate([np.arange(ends[i],ends[i+1])for i in ids]);ix=torch.as_tensor(arr,device='cuda')
  batch=block(inputs.rows['train'],ids)
  for k in active:
   net=nets[k].train();opt[k].zero_grad(set_to_none=True)
   corr=np.flatnonzero(mask[arr])
   scores,aux,bank=net.run(batch,corr,donor)
   if k=='E4':
    if donor is not None:used+=len(corr)
    if bank is not None:donor=bank
   loss=marginal_bce(scores[:,:2],Y[ix],C[ix])+.1*aux
   assert torch.isfinite(loss);loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
   opt[k].step()
  pos=end
  if time.time()-last>=45:
   save();note(stage='training',epoch=epoch,pos=pos,of=len(order),active=active,used=used);last=time.time()
 pred=evaluate('val',inputs,active)
 for k in active:
  stats=m.a2.val_stats(va,pred[k]);leaf=root/k;leaf.mkdir(exist_ok=True)
  if k not in best or m.a2.rank(stats)>m.a2.rank(best[k]['metrics']):
   m.atomic_torch(leaf/'best.pt',nets[k].state_dict())
   snap(leaf/'val.npz',probability=pred[k],position_id=va.keys,y=va.y,c=va.c)
   best[k]=dict(epoch=epoch,metrics=stats,sha=m.sha(leaf/'best.pt'),valsha=m.sha(leaf/'val.npz'))
  if epoch>=100 or epoch-best[k]['epoch']>=10:
   if k=='E4':assert used>0
   frozen[k]=dict(best[k],trained_epochs=epoch)
   write(leaf/'frozen.json',frozen[k])
 note(stage='val',epoch=epoch,seconds=time.time()-start,used=used,best={k:v['epoch']for k,v in best.items()},frozen=list(frozen))
 epoch+=1;order=None;pos=0;save();last=time.time()
 if time.time()>limit:sys.exit(0)
pending=[]
for k in keys:
 leaf=root/k
 assert m.sha(leaf/'best.pt')==best[k]['sha'] and m.sha(leaf/'val.npz')==best[k]['valsha']
 if not (leaf/'test.npz').exists():
  with (leaf/'TEST_STARTED').open('x')as f:f.write(str(time.time()))
  nets[k].load_state_dict(torch.load(leaf/'best.pt',weights_only=True));pending.append(k)
if pending:
 for k,pr in evaluate('test',inputs,pending).items():snap(root/k/'test.npz',position_id=te.keys,y=te.y,c=te.c,probability=pr)
result={}
for k in keys:
 leaf=root/k
 with np.load(leaf/'val.npz')as f:
  val=f['probability'];assert np.array_equal(f['position_id'],va.keys)
  val_metrics=m.a2.val_stats(va,val)
  assert m.a2.rank(val_metrics)==m.a2.rank(best[k]['metrics'])
 with np.load(leaf/'test.npz') as f:prob=f['probability']
 result[k]=dict(selection=frozen[k],test=validate(te,leaf/'test.npz',prob),domain=dom,layer=layer,arm=k,n=len(te.y),test_sha=m.sha(leaf/'test.npz'),extra_model_replay='waived')
 write(leaf/'accepted.json',result[k])
write(root/'result.json',result);note(stage='accepted')
