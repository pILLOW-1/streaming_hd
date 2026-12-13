import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from state_model import _NativeFilter,torch_filter,native_kernel
from torch.nn import functional as F
import hashlib,shutil
K=(1,4,8,16)
A=('E1','E2','E3','E4')
local=Path('/tmp')/HERE.name/'pooled'
def dest(d,l):
 return local/d/str(l)
def cache(d,l):
 m.setup()
 p=dest(d,l);p.mkdir(parents=True,exist_ok=True)
 with (p/'owner').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (p/'ok').exists():return
  inp=Inputs(d,l,['train','val'])
  pin={}
  for part in ('train','val'):
   v=torch.cat(inp.rows[part]).numpy()
   assert shutil.disk_usage(p).free>v.nbytes+2**30
   np.save(p/part,v)
   pin[part]=hashlib.sha256(memoryview(v).cast('B')).hexdigest()
  write(p/'ok',dict(hash=pin,source=inp.proof))
def load(d,l):
 p=dest(d,l);meta=m.rd(p/'ok')
 arr=[]
 for part in ['train','val']:
  x=np.load(p/(part+'.npy'),mmap_mode='c')
  assert hashlib.sha256(memoryview(x).cast('B')).hexdigest()==meta['hash'][part]
  arr.append(torch.from_numpy(x).cuda())
 return arr
def init(arm,width):
 torch.manual_seed(42)
 model=w.StateModel(width*(1+(arm in ('E3','E4'))))
 return torch.stack([torch.cat([h.weight[0],h.bias]) for h in (model.step,model.recovery,model.reentry)])
def features(a,x,y):
 if a=='E1':return x-y
 if a=='E2':return x,x-y
 return torch.cat((x,y if a=='E3' else x-y),1)
def joint(X,ws,keys,lengths):
 x=X[0];res=[]
 for i,(a,k) in enumerate(keys):
  z=features(a,x,X[k]);W=ws[i]
  if a=='E2':
   s=F.linear(z[0],W[:1,:-1],W[:1,-1]);h=F.linear(z[1],W[1:,:-1],W[1:,-1]);v=torch.cat((s,h),1)
  else:v=F.linear(z,W[:,:-1],W[:,-1])
  res.append(v)
 return _NativeFilter.apply(torch.cat(res),tuple(lengths)*len(keys)).view(len(keys),len(x),4)
def gate():
 m.setup();assert native_kernel()
 keys=[(a,k)for k in (1,4)for a in A]
 X={k:torch.randn(14,12,device='cuda',dtype=torch.float64)for k in (0,1,4)}
 ws=[init(a,12).cuda().double().requires_grad_()for a,k in keys]
 got=joint(X,ws,keys,[3,1,10]);targets=torch.randint(0,2,(14,2),device='cuda').double()
 loss=F.binary_cross_entropy(got[:,:,:2],targets.expand(len(keys),-1,-1),reduction='sum')/14
 grads=torch.autograd.grad(loss,ws)
 for i,(a,k) in enumerate(keys):
  x=X[0];y=X[k];W=ws[i]
  z=torch.stack([(x-y if a=='E1' or (a=='E2' and j) else x if a=='E2' else torch.cat([x,y if a=='E3' else x-y],1))@W[j,:-1]+W[j,-1]for j in range(3)],1)
  ref=torch_filter(z,[3,1,10])
  g=torch.autograd.grad(w.marginal_bce(ref[:,:2],*targets.T),W)[0]
  torch.testing.assert_close(g,grads[i],atol=1e-9,rtol=1e-8)
  torch.testing.assert_close(ref,got[i],atol=1e-9,rtol=1e-8)
 print('DELTA_GATE_PASS')
def leaf(d,l,a,k):
 return ROOT/d/a/f'layer_{l:02d}_k{k}'
def train(d,l):
 m.setup();start=time.time()
 keys=[(a,k) for k in K if k<l for a in A]
 if all((leaf(d,l,*key)/'DONE.json').exists()for key in keys):return
 path=ROOT/'control'/f'{d}_{l}.pt'
 X={k:load(d,l-k)for k in (0,*K) if k<l}
 t,v=[m.Dataset(d,p) for p in ('train','val')]
 assert not set(t.group)&set(v.group)
 for xs in X.values():assert [len(x)for x in xs]==[len(t.y),len(v.y)]
 ends=np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in t.records])]
 L=[len(r['retained_original_step_ids'])for r in v.records]
 cm=w.correction_positions(v.records)
 y=torch.as_tensor(np.stack([t.y,t.c],1),dtype=torch.float,device='cuda')
 ws=[torch.nn.Parameter(init(a,5120).cuda())for a,k in keys]
 opt=torch.optim.Adam(ws,lr=.001,weight_decay=.01,foreach=True)
 rng=np.random.default_rng(42)
 pins=dict(inputs=[m.rd(dest(d,l-k)/'ok')['hash']for k in X],source={i.name:m.sha(i)for i in HERE.glob('*.py')},split=m.sha(HERE/'SPLIT.json'))
 best=[None]*len(keys);epochs=[0]*len(keys);epoch=1
 if path.exists():
  state=torch.load(path,weights_only=False,map_location='cpu');assert state['pins']==pins
  for W,T in zip(ws,state['ws']):W.data.copy_(T)
  opt.load_state_dict(state['opt']);rng.bit_generator.state=state['rng'];best=state['best'];epochs=state['epochs'];epoch=state['epoch']
  torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
 def save():
  m.atomic_torch(path,dict(pins=pins,ws=[W.detach().cpu()for W in ws],opt=opt.state_dict(),rng=rng.bit_generator.state,best=best,epochs=epochs,epoch=epoch,torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
 deadline=m.rd(ROOT/'BUDGET.json')['deadline']-100
 if epoch==1:save()
 last=time.time()
 while epoch<=100:
  active=[i for i,b in enumerate(best)if not b or epoch-1-b['epoch']<10]
  if not active:break
  if time.time()>=deadline or (ROOT/'STOP').exists():save();return
  pp=[ws[i]for i in active];kk=[keys[i]for i in active]
  order=rng.permutation(len(t.records)).tolist()
  for ids,end in w.batches(t.records,order):
   ix=torch.as_tensor(np.concatenate([np.arange(ends[i],ends[i+1])for i in ids]),device='cuda')
   opt.zero_grad(set_to_none=True)
   ev=joint({k:xs[0].index_select(0,ix)for k,xs in X.items()},pp,kk,[int(ends[i+1]-ends[i])for i in ids])
   loss=F.binary_cross_entropy(ev[:,:,:2],y[ix].expand(len(active),-1,-1),reduction='sum')/len(ix)
   loss.backward();opt.step()
  with torch.no_grad():pred=joint({k:xs[1]for k,xs in X.items()},pp,kk,L).cpu().numpy()
  for i,z in zip(active,pred):
   a,k=keys[i];epochs[i]=epoch;pr=w.probability_array(z[:,:2]);stats=m.a2.val_stats(v,pr)
   if best[i] is None or m.a2.rank(stats)>m.a2.rank(best[i]['metrics']):
    rh=z[:,2].copy()
    best[i]=dict(arm=a,domain=d,layer=l,gap=k,epoch=epoch,metrics=stats,val_correction_rho=w.val_correction_rho(rh,v.c,cm),weight=ws[i].detach().cpu().clone(),pr=pr,rho=rh)
  print('EPOCH',d,l,epoch,len(active),round(time.time()-start,1),torch.cuda.max_memory_reserved(),flush=True)
  epoch+=1
  if time.time()-last>65:save();last=time.time()
 save()
 for i,(a,k) in enumerate(keys):
  p=leaf(d,l,a,k);p.mkdir(exist_ok=True,parents=True)
  if (p/'DONE.json').exists():continue
  b=best[i].copy();m.atomic_torch(p/'best.pt',b.pop('weight'));snap(p/'val.npz',probability=b.pop('pr'),rho=b.pop('rho'),position_id=v.keys,y=v.y,c=v.c)
  write(p/'DONE.json',dict(b,trained_epochs=epochs[i],checkpoint_sha256=m.sha(p/'best.pt'),val_prediction_sha256=m.sha(p/'val.npz')))
 write(ROOT/'control'/f'finished_{d}_{l}.json',dict(time=time.time(),count=len(keys),seconds=time.time()-start))

def finalize(d,a):
 m.setup()
 out=ROOT/d/a
 with (out/'.test.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (out/'TEST_COMPLETE.json').exists():
   best=max((m.rd(leaf(d,l,a,k)/'DONE.json')for l in range(2,65)for k in K if k<l),key=lambda b:m.a2.rank(b['metrics']))
   l=best['layer'];k=best['gap'];p=leaf(d,l,a,k)
   assert m.sha(p/'best.pt')==best['checkpoint_sha256'] and m.sha(p/'val.npz')==best['val_prediction_sha256']
   if (out/'FROZEN.json').exists():assert m.rd(out/'FROZEN.json')==best
   else:write(out/'FROZEN.json',best)
   with np.load(p/'val.npz') as v:
    pv=v['probability'];th=[m.stream.select_threshold(v['y'],pv[:,0]),m.stream.select_threshold(v['c'],pv[:,:2].sum(1))]
   path=out/'test.npz'
   if not path.exists():
    assert not(out/'TEST_STARTED.json').exists()
    x,y=[Inputs(d,j,['test'])for j in (l,l-k)];t=x.data['test']
    assert np.array_equal(t.keys,y.data['test'].keys)
    W=torch.load(p/'best.pt',weights_only=True,map_location='cuda')
    X={0:torch.cat(x.rows['test']).cuda(),k:torch.cat(y.rows['test']).cuda()}
    write(out/'TEST_STARTED.json',dict(time=time.time(),selection=best))
    pred=joint(X,[W],[(a,k)],[len(row)for row in x.rows['test']])[0].cpu().numpy()
    pr=w.probability_array(pred[:,:2]);snap(path,position_id=t.keys,y=t.y,c=t.c,step=pr[:,0],prefix=pr[:,:2].sum(1),probability=pr)
   with np.load(path) as v:
    metrics={}
    for j,(level,target)in enumerate([('step','y'),('prefix','c')]):
     yy=v[target];score=v[level];metrics[level]=m.stream.evaluate_metrics(yy,score,th[j])
     metrics[level]['BCE']=float(w.log_loss(yy,np.clip(score,1e-15,1-1e-15),labels=[0,1]))
   write(out/'TEST_COMPLETE.json',dict(status='FROZEN_TEST_SAVED_PENDING_INDEPENDENT_ACCEPTANCE',metrics=metrics,selection=best,prediction_sha256=m.sha(path)))
  import accept
  if not(out/'INDEPENDENT_ACCEPTANCE.json').exists():accept.run(d,a)
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='gate':gate()
 elif cmd=='final':finalize(*sys.argv[2:])
 else:dict(cache=cache,train=train)[cmd](sys.argv[2],int(sys.argv[3]))

