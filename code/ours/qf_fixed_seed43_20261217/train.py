from worker import *
from events import Events,block,weighted
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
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
  arr=f['probability']; assert np.allclose(arr,prob) and np.isfinite(arr).all() and arr.min()>=0 and arr.shape==(len(data.y),2) and arr.max()<=1
  result={};hist=[]
  for rec in data.records:
   ids=rec['retained_original_step_ids'];assert all(i<j for i,j in zip(ids,ids[1:]))
   hist.extend(np.maximum.accumulate([0]+list(rec['prefix_hallucination'][:-1])))
  assert np.array_equal(data.keys,[r['sample_id']+':'+str(i) for r in data.records for i in r['retained_original_step_ids']])
  h=np.asarray(hist,bool)
  for key,t,v in [('step',data.y,arr[:,0]),('prefix',data.c,arr[:,1])]:
   y=np.array(t,bool);a=y|~h;b=y|h;r=h[~y].mean()
   def auc(idx):return float(roc_auc_score(y[idx],v[idx]))
   overall,pre,post=auc(slice(None)),auc(a),auc(b)
   assert abs(overall-(1-r)*pre-r*post)<1e-10
   # Independent saved-score pair count including ties.
   neg=np.sort(v[~y]);pos=v[y]
   assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-overall)<1e-10
   result[key]=dict(AUROC=overall,A_pre=pre,A_post=post,r=float(r))
  return result
m.setup()
keys=cfg['variants']
def bounds(d):return np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in d.records])]
def index(ends,ids):return np.concatenate([np.arange(ends[i],ends[i+1])for i in ids])
def evaluate(d,rows,nets):
 res={k:[]for k in nets};ends=bounds(d)
 with torch.no_grad():
  for ids,_ in batches(d.records,list(range(len(d.records)))):
   b=block(rows,ids);ix=index(ends,ids)
   for k,net in nets.items():res[k].append(net.eval()(b).cpu().numpy())
 return {k:probability_array(np.concatenate(v))for k,v in res.items()}
def rank(v):return v['mean_AUROC'],v['mean_AP'],-v['mean_BCE']
def fit(dep,inp):
 dr=root/str(dep);dr.mkdir(exist_ok=True);path=dr/'resume.pt'
 tr,va=inp.data['train'],inp.data['val']
 ends=bounds(tr)
 Y=torch.as_tensor(tr.y,device='cuda',dtype=torch.double);C=torch.as_tensor(tr.c,device='cuda',dtype=torch.double)
 nets={};opt={};best={};frozen={};epoch=1;pos=0;order=None
 for k in keys:
  torch.manual_seed(42);nets[k]=Events(k).cuda()
  opt[k]=torch.optim.Adam(nets[k].parameters(),lr=.001,weight_decay=.01)
 rng=np.random.default_rng(42)
 def save():
  m.atomic_torch(path,dict(models={k:n.state_dict()for k,n in nets.items()},optim={k:o.state_dict()for k,o in opt.items()},best=best,frozen=frozen,epoch=epoch,pos=pos,order=order,rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),proof=inp.proof))
 if path.exists():
  s=torch.load(path,map_location='cpu',weights_only=False)
  assert s['proof']==inp.proof
  for k in keys:nets[k].load_state_dict(s['models'][k]);opt[k].load_state_dict(s['optim'][k])
  best,frozen,epoch,pos,order=[s[x]for x in 'best frozen epoch pos order'.split()]
  rng.bit_generator.state=s['rng'];torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state(s['cuda'])
 save();last=time.time()
 while len(frozen)<len(keys):
  active=[k for k in keys if k not in frozen];start=time.time()
  if order is None:order=rng.permutation(len(tr.records)).tolist()
  for ids,end in batches(tr.records,order,pos):
   if time.time()>limit:save();note(stage='paused',dep=dep,epoch=epoch,pos=pos);sys.exit(0)
   ix=index(ends,ids);b=block(inp.rows['train'],ids)
   for k in active:
    net=nets[k].train();opt[k].zero_grad(set_to_none=True)
    loss=marginal_bce(net(b),Y[ix],C[ix])
    assert torch.isfinite(loss);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    opt[k].step()
   pos=end
   if time.time()-last>55:save();note(stage='train',dep=dep,epoch=epoch,pos=pos,total=len(order));last=time.time()
  preds=evaluate(va,inp.rows['val'],{k:nets[k]for k in active})
  for k,pr in preds.items():
   stats=weighted(va,pr);dst=dr/k;dst.mkdir(exist_ok=True)
   if k not in best or rank(stats)>rank(best[k]['metrics']):
    m.atomic_torch(dst/'best.pt',nets[k].state_dict())
    snap(dst/'val.npz',probability=pr,position_id=va.keys,y=va.y,c=va.c)
    best[k]=dict(layer=dep,epoch=epoch,metrics=stats,sha=m.sha(dst/'best.pt'),valsha=m.sha(dst/'val.npz'))
   if epoch>=100 or epoch-best[k]['epoch']>=10:frozen[k]=dict(best[k],trained_epochs=epoch)
  note(stage='val',dep=dep,epoch=epoch,seconds=time.time()-start,best={k:v['epoch']for k,v in best.items()},frozen=list(frozen))
  epoch+=1;order=None;pos=0;save();last=time.time()
 write(dr/'frozen.json',frozen);return frozen

dep=int(job);assert cfg['layers'][dom]==dep
note(stage='load',dep=dep)
inp=Inputs(dom,dep,['train','val'])
va=inp.data['val']
assert not set(inp.data['train'].group)&set(va.group)
f=root/job/'frozen.json'
best=m.rd(f) if f.exists() else fit(dep,inp)
result={}
for k,z in best.items():
 dst=root/job/k
 assert m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
 with np.load(dst/'val.npz') as arr:pr=arr['probability']
 assert rank(weighted(va,pr,True))==rank(z['metrics'])
 result[k]=dict(val=validate(va,dst/'val.npz',pr),selection=z,domain=dom,n=len(va.y),test_evaluated=False)
write(root/'result.json',result);note(stage='val_verified')

del inp
torch.cuda.empty_cache()
assert len(best)==1 and k=='QF' and z==m.rd(f)[k]
inp=Inputs(dom,dep,['test']);te=inp.data['test']
assert all(not set(te.group)&set(m.Dataset(dom,p).group) for p in ['train','val'])
out=dst/'test.npz'
if not out.exists():
 net=Events(k).cuda()
 net.load_state_dict(torch.load(dst/'best.pt',weights_only=True))
 assert time.time()<limit
 (dst/'TEST_STARTED').open('x').close()
 pr=evaluate(te,inp.rows['test'],{k:net})[k]
 snap(out,position_id=te.keys,y=te.y,c=te.c,probability=pr)
result=validate(te,out,np.load(out)['probability'])
write(root/'test_result.json',dict(test=result,domain=dom,positions=len(te.y),sha=m.sha(out),checkpoint=z['sha'],replay='waived'))
note(stage='test_verified')
