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
 Y=torch.as_tensor(tr.y,device='cuda',dtype=torch.float);C=torch.as_tensor(tr.c,device='cuda',dtype=torch.float)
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
 last=time.time()
 while len(frozen)<len(keys):
  active=[k for k in keys if k not in frozen];start=time.time()
  if order is None:order=rng.permutation(len(tr.records)).tolist()
  for ids,end in batches(tr.records,order,pos):
   if time.time()>limit:save();note(stage='paused',dep=dep,epoch=epoch,pos=pos);sys.exit(0)
   ix=index(ends,ids);b=block(inp.rows['train'],ids)
   for k in active:
    net=nets[k].train();opt[k].zero_grad(set_to_none=True)
    loss=torch.nn.functional.binary_cross_entropy(net(b),torch.stack((Y[ix],C[ix]),1),reduction='sum')/len(ix)
    assert torch.isfinite(loss);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
    opt[k].step()
   pos=end
   if time.time()-last>55:save();note(stage='train',dep=dep,epoch=epoch,pos=pos,total=len(order));last=time.time()
  preds=evaluate(va,inp.rows['val'],{k:nets[k]for k in active})
  for k,pr in preds.items():
   stats=weighted(va,pr);dst=dr/k;dst.mkdir(exist_ok=True)
   if k not in best or rank(stats)>rank(best[k]['metrics']):
    best[k]=dict(metrics=stats,epoch=epoch,params={n:v.detach().cpu().clone()for n,v in nets[k].state_dict().items()},val=pr)
   z=best[k];es=ep=z['epoch']
   if epoch>=100 or epoch-es>=10:
    metrics=z['metrics']
    m.atomic_torch(dst/'best.pt',z['params'])
    snap(dst/'val.npz',probability=z['val'],position_id=va.keys,y=va.y,c=va.c)
    frozen[k]=dict(layer=dep,step_epoch=es,prefix_epoch=ep,trained_epochs=epoch,metrics=metrics,sha=m.sha(dst/'best.pt'),valsha=m.sha(dst/'val.npz'))
  note(stage='val',dep=dep,epoch=epoch,seconds=time.time()-start,best=[es,ep],frozen=list(frozen))
  epoch+=1;order=None;pos=0
  if time.time()-last>90:save();last=time.time()
 write(dr/'frozen.json',frozen);return frozen
orig=ROOT.parent/cfg['previous']/dom/'ThreeIndependentMLP'
fixed=cfg['fixed'][dom]
if job=='prepare':
 dep=fixed
 (root/('claim'+str(dep))).mkdir(exist_ok=True)
 leaf=orig/f'layer_{dep:02d}'
 z=m.rd(leaf/'DONE.json')
 assert z['domain']==dom and z['layer']==dep and z['arm']=='ThreeIndependentMLP'
 assert m.sha(leaf/'val.npz')==z['val_prediction_sha256'] and m.sha(leaf/'best.pt')==z['checkpoint_sha256']
 dst=root/str(dep)/keys[0];dst.mkdir(parents=True,exist_ok=True)
 import shutil
 for name in ['val.npz','best.pt']:shutil.copyfile(leaf/name,dst/name)
 write(dst.parent/'frozen.json',{keys[0]:dict(layer=dep,step_epoch=z['epoch'],prefix_epoch=z['epoch'],trained_epochs=z['trained_epochs'],metrics=z['metrics'],sha=z['checkpoint_sha256'],valsha=z['val_prediction_sha256'])})
 write(root/'ready.json',dict(policy='joint position VAL'));sys.exit()
records={}
if job!='finish':
 dep=int(job);assert dep in range(1,65)
 if (root/job/'frozen.json').exists():sys.exit()
 note(stage='load',dep=dep)
 inp=Inputs(dom,dep,['train','val'])
 assert not set(inp.data['train'].group)&set(inp.data['val'].group)
 fit(dep,inp);sys.exit()
va=m.Dataset(dom,'val');tr=m.Dataset(dom,'train');te=m.Dataset(dom,'test')
assert not set(tr.group)&set(te.group) and not set(va.group)&set(te.group)

for dep in range(1,65):
 records[dep]=m.rd(root/str(dep)/'frozen.json')
 for k in keys:
  z=records[dep][k]
  assert z['layer']==dep and z['trained_epochs']==min(100,max(z['step_epoch'],z['prefix_epoch'])+10)
choice={k:max([v[k] for v in records.values()],key=lambda x:rank(x['metrics']))for k in keys}
if (root/'choice.json').exists():assert m.rd(root/'choice.json')==choice
else:write(root/'choice.json',choice)


result={}
for dep in sorted(set(z['layer'] for z in choice.values())):
 if dep!=fixed:inp=Inputs(dom,dep,['test'])

 pending={}
 for k,z in choice.items():
  if z['layer']!=dep:continue
  dst=root/str(dep)/k;out=root/k;out.mkdir(exist_ok=True)
  assert m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
  with np.load(dst/'val.npz')as f:
   assert np.array_equal(f['position_id'],va.keys)
   assert np.array_equal(f['y'],va.y) and np.array_equal(f['c'],va.c)
   assert np.allclose(rank(weighted(va,f['probability'],True)),rank(z['metrics']),atol=1e-8,rtol=0)
  if dep==fixed:
   import shutil
   assert m.sha(orig/'test.npz')==m.rd(orig/'INDEPENDENT_ACCEPTANCE.json')['prediction_sha256']
   shutil.copyfile(orig/'test.npz',out/'test.npz')
  if not (out/'test.npz').exists():
   net=Events(k).cuda();net.load_state_dict(torch.load(dst/'best.pt',weights_only=True));pending[k]=net
 if pending:
  if time.time()>limit:sys.exit(0)
  for k in pending:(root/k/'TEST_STARTED').open('x').close()
  for k,pr in evaluate(te,inp.rows['test'],pending).items():snap(root/k/'test.npz',position_id=te.keys,y=te.y,c=te.c,probability=pr)
for k in keys:
 out=root/k/'test.npz'
 with np.load(out)as f:pr=f['probability']

 result[k]=dict(val=validate(va,root/str(choice[k]['layer'])/k/'val.npz',np.load(root/str(choice[k]['layer'])/k/'val.npz')['probability']),selection=choice[k],candidates=[x[k] for x in records.values()],test=validate(te,out,pr),domain=dom,layer=choice[k]['layer'],arm=k,n=len(te.y),test_sha=m.sha(out),combined_val_verified=True,extra_model_replay='waived')
write(root/'result.json',result);note(stage='accepted')
