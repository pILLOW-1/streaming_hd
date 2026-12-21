import fit as h
import sys,gc,json,time,hashlib,shutil
from pathlib import Path
import numpy as np, torch
from events import Arm
cfg=h.m.rd(h.HERE/'config.json')
for name,sha in cfg['historical_sha256'].items():assert h.m.sha(h.HERE/name)==sha
dom=h.dom;i=int(sys.argv[2]);assert cfg['layers'][dom]==i
h.m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
root=Path('/tmp')/h.HERE.name/dom
root.mkdir(exist_ok=True,parents=True)
key='ReProbe';original=h.make
def note(stage,**kw):
 v=dict(stage=stage,domain=dom,t=time.time(),**kw)
 h.save(root/(str(i)+'.status.json'),v);print(json.dumps(v),flush=True)
def load(parts):
 note('load',parts=parts)
 if dom=='Science':
  import buffered_bf as bf
  cap=Path('/sys/fs/cgroup/memory.max')
  use_disk=not cap.exists() or (cap.read_text().strip().isdigit() and int(cap.read_text())<43*1024**3)
  data=bf.enable()(dom,i,parts,use_disk)
  def pack(part):
   p=h.Pack.__new__(h.Pack);p.d=data.data[part]
   p.z,p.lens,p.end,p.tr,_=data.rows[part]
   if p.end[-1]<700000:p.z=p.z.cuda()
   assert p.tr[-1]==len(p.d.y)
   return p
 else:
  data=h.Inputs(dom,i,parts)
  def pack(part):return h.Pack(data,part)
 h.save(root/(parts[0]+'_proof.json'),data.proof)
 return [pack(part) for part in parts]
def setup(k):
 h.root=root/'fits'/k;h.tag=k
 h.make=lambda method,width:Arm(k,width)
 h.status=lambda **kw:note('fit',arm=k,**kw)
def store(path,data,p):
 with path.open('wb') as f:np.savez_compressed(f,position_id=data.keys,y=data.y,probability=p)
 with np.load(path,allow_pickle=False) as f:
  assert np.array_equal(f['position_id'],data.keys) and np.array_equal(f['y'],data.y) and np.array_equal(f['probability'],p)
tr,va=load(['train','val'])
assert not set(tr.d.group)&set(va.d.group)
results={}
for k in ['LSE']:
 setup(k)
 h.fit(key,i,tr,va)
 src=h.root/key/str(i)
 z=h.m.rd(src/'DONE.json')
 assert h.m.sha(src/'best.pt')==z['checkpoint_SHA256'] and h.m.sha(src/'val.npz')==z['VAL_SHA256']
 p,a=h.verify(src/'val.npz',va.d,key);assert h.rank(a)==h.rank(z['metrics'])
 dst=root/str(i)/k;dst.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(src/'best.pt',dst/'best.pt')
 store(dst/'val.npz',va.d,p)
 selection=dict(layer=i,epoch=z['epoch'],update=z['update'],sha=z['checkpoint_SHA256'],valsha=h.m.sha(dst/'val.npz'),rank=h.rank(a),native_val_sha=z['VAL_SHA256'])
 results[k]=dict(domain=dom,selection=selection,val=a)
 note('selected',arm=k,epoch=z['epoch'],auc=a['AUROC'])
 gc.collect();torch.cuda.empty_cache()
h.save(root/'frozen.json',results)
groups=set(va.d.group)|set(tr.d.group)
del tr,va
gc.collect();torch.cuda.empty_cache()
if time.time()>h.deadline-140:sys.exit()
te,=load(['test'])
assert not groups&set(te.d.group)
for k,z in results.items():
 setup(k)
 dst=root/str(i)/k
 assert h.m.sha(dst/'best.pt')==z['selection']['sha']
 net=h.make(key,5120);net.load_state_dict(torch.load(dst/'best.pt',map_location='cpu',weights_only=True));net.cuda()
 (dst/'TEST_STARTED').open('x').close()
 p=h.predict(net,key,te)
 h.snap(dst/'native.npz',key,te.d,p)
 p,a=h.verify(dst/'native.npz',te.d,key)
 store(dst/'test.npz',te.d,p)
 z.update(temperature=float(net.log_tau.detach().exp().item()),test=a,test_evaluations=1,positions=len(p),sha=h.m.sha(dst/'test.npz'),replay='waived')
 del net
h.save(root/'tested.json',results)
note('test_verified')
