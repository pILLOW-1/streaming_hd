from pathlib import Path
import subprocess,sys,os
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(*a):subprocess.run([sys.executable,'-u',*a],env=env,check=True)
if len(sys.argv)==2:
 import json
 cfg=json.loads(Path('config.json').read_text())
 run('worker.py','gate')
 run('driver.py','gate','check')
 def launch(*a):return subprocess.Popen([sys.executable,'-u',*a],env=env)
 cache=launch('source_cache.py','0')
 jobs=[launch('driver.py',d,str(cfg['layers'][d])) for d in ['Logic','Factuality']]
 if cache.wait()==0:jobs.append(launch('driver.py','Science','47'))
 codes=[j.wait() for j in jobs]
 assert len(codes)==3 and not any(codes),codes
 print('DRAINED')
 sys.exit()
if sys.argv[1]=='gate':
 from state_model import _NativeFilter,torch_filter,torch,native_kernel
 assert native_kernel() is not None
 torch.manual_seed(42)
 x=torch.randn(13,3,dtype=torch.double,requires_grad=True)
 lens=(4,1,8)
 a=_NativeFilter.apply(x,lens);b=torch_filter(x,lens)
 torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-12)
 g=torch.randn_like(a)
 for v in [g,torch.zeros_like(a).index_put_((torch.tensor([3]),torch.tensor([1])),torch.ones(1,dtype=x.dtype))]:
  da,db=[torch.autograd.grad(o,x,v,retain_graph=True)[0] for o in [a,b]]
  torch.testing.assert_close(da,db,rtol=1e-10,atol=1e-12)
 assert da[:,0].abs().max()==0 and da[:4,1:].abs().max()>0 and da[4:].abs().max()==0
 from state_model import StateModel
 net=StateModel(8)
 e=torch.randn(13,8)
 out=net.forward_batch_events(e,lens)
 torch.testing.assert_close(out, net.forward_batch_events(e*torch.arange(1,14)[:,None],lens))
 for i,head in [(0,net.step),(2,net.recovery),(3,net.reentry)]:
  torch.testing.assert_close(out[:,i],head(e/e.norm(dim=-1,keepdim=True)).sigmoid().flatten())
 print('GRADIENT PASS',da[:4,0].tolist())
 sys.exit()
from worker import *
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

dom=sys.argv[1];layer=int(sys.argv[2])
cfg=m.rd(HERE/'config.json')
assert layer==cfg['layers'][dom]
m.setup()
inputs=Inputs(dom,layer,['train','val'])
ranked=[]
for arm,wd in cfg['grid'].items():
 fit(dom,layer,inputs,arm,wd)
 folder=ROOT/dom/arm/f'layer_{layer:02d}'
 if not (folder/'DONE.json').exists() or time.time()>m.rd(ROOT/'BUDGET.json')['deadline']-100:sys.exit(2)
 rec=m.rd(folder/'DONE.json')
 assert rec['arm']==arm and rec['weight_decay']==wd and rec['trained_epochs']==min(100,rec['epoch']+10)
 assert m.sha(folder/'val.npz')==rec['val_prediction_sha256']
 with np.load(folder/'val.npz',allow_pickle=False) as pred: vals=pred['probability']
 validate(inputs.data['val'],folder/'val.npz',vals)
 assert m.a2.rank(m.a2.val_stats(inputs.data['val'],vals))==m.a2.rank(rec['metrics'])
 ranked.append(rec)
del inputs
best=max(ranked,key=lambda item:m.a2.rank(item['metrics']))
selection=dict(winner=best['arm'],candidates=ranked)
freeze=ROOT/dom/'WD_FROZEN.json'
if freeze.exists(): assert m.rd(freeze)==selection
else: write(freeze,selection)
dest=ROOT/dom/best['arm']
leaf=dest/f'layer_{layer:02d}'
finalize(dom,best['arm'])
z=m.rd(dest/'TEST_COMPLETE.json')
assert z['selection']==best
z['sweep']=selection
tr,va,te=[m.Dataset(dom,k)for k in ['train','val','test']]
assert not (set(tr.group)&set(te.group) or set(va.group)&set(te.group))
assert m.sha(dest/'test.npz')==z['prediction_sha256']
for part,data,path in [('val',va,leaf),('test',te,dest)]:
 f=path/(part+'.npz')
 with np.load(f)as ar:pr=ar['probability']
 z[part]=validate(data,f,pr)
 if part=='val':assert m.a2.rank(m.a2.val_stats(data,pr))==m.a2.rank(z['selection']['metrics'])
 else:
  for t in ('step','prefix'):assert abs(z[part][t]['AUROC']-z['metrics'][t]['AUROC'])<1e-6
z.update(domain=dom,n=len(te.y),layer=layer,status='VERIFIED',extra_replay='WAIVED')
write(ROOT/dom/'result.json',z)
print(dom,'VERIFIED',z['test'])
