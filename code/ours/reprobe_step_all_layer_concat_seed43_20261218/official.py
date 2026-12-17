import os,time,json,sys,math,hashlib,fcntl,gc,resource
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ast
def official_class():
 # Load unmodified upstream class and base constructor, omitting Hub-only dependencies.
 env={'torch':torch,'nn':torch.nn,'F':F,'log':__import__('logging').getLogger()}
 for name in ['uncertainty_head_base','uncertainty_head_claim']:
  path=Path(__file__).parent/(name+'.py')
  tree=ast.parse(path.read_text())
  tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef)]
  if name.endswith('base'):tree.body[0].body=[n for n in tree.body[0].body if getattr(n,'name','')=='__init__']
  exec(compile(tree,str(path),'exec'),env)
 return env['UncertaintyHeadClaim']
Claim=official_class()
class Cached:
 def feature_dim(self):return 327680
def make(k,width):
 assert k=='ReProbe' and width==327680
 return Claim(Cached(),head_dim=512,n_layers=1,n_heads=16,dropout=.1,mask_future_tokens=True)

from metrics import metrics,threshold,operating
from feature_inputs import Inputs,HERE,m
R=Path('/workspace/qwen_relation/results')/HERE.name
deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
recipes=json.loads((HERE/'recipes.json').read_text())
recipes['ReProbe'].update(epochs=3,batch=32,physical_batch=4,accumulation=8)
dom,tag=sys.argv[1:3]
root=R/dom
def save(path,o):
 t=path.with_suffix('.tmp'+str(os.getpid()));t.write_text(json.dumps(o,allow_nan=False));t.replace(path)
def status(**v):
 v.update(t=time.time(),mem=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 save(root/(tag+'.json'),v);print(dom,tag,v,flush=True)
def labels(d,k):
 assert list(d.keys)==[r['sample_id']+':'+str(i) for r in d.records for i in r['retained_original_step_ids']]
 return np.array(d.y if k=='ReProbe' else d.c,dtype=np.int8)

import shutil,tempfile
WIDTH=64*5120
class Pack:
 def __init__(self,d,lens,folder):
  self.d=d;self.lens=np.asarray(lens);self.end=np.r_[0,np.cumsum(self.lens)]
  assert len(lens)==len(d.keys) and min(lens)>0
  self.path=folder
  self.layers=[]
 def append(self,x,part):
  assert list(x.data[part].keys)==list(self.d.keys)
  path=self.path/(part+str(len(self.layers))+'.bin')
  with path.open('xb') as h:
   i=0
   for z,ns in x.rows[part]:
    assert np.array_equal(self.lens[i:i+len(ns)],ns) and tuple(z.shape)==(sum(ns),5120)
    z.contiguous().view(torch.int16).numpy().tofile(h);i+=len(ns)
   assert i==len(self.lens)
  self.layers.append(torch.from_file(str(path),shared=False,size=int(self.end[-1])*5120,dtype=torch.bfloat16).view(-1,5120))
 def gather(self,ix):
  assert len(self.layers)==64
  # Explicit layer-major order within each token, no averaging.
  idx=torch.as_tensor(ix.reshape(-1))
  z=torch.empty((len(idx),64,5120),dtype=torch.bfloat16)
  for j,layer in enumerate(self.layers):
   torch.index_select(layer,0,idx,out=z[:,j,:])
  return z.view(*ix.shape,WIDTH).cuda().float()
from concurrent.futures import ThreadPoolExecutor
from retained_history import select_retained
from functools import lru_cache
import mmap
@lru_cache(None)
def bank(domain,part):return m.old_data(domain,part)
def load(parts,folder):
 assert m.sha(HERE/'SPLIT.json')==m.rd(HERE/'config.json')['split_sha256']
 packs={};wanted={};spans={};sources={}
 for part in parts:
  d=m.Dataset(dom,part)
  for row in d.records:
   sid=row['sample_id'];assert sid not in wanted
   wanted[sid]=(part,row)
 if dom=='Science':
  import source_cache as sc
  manifest=sc.BASE/'SCIENCE_MANIFEST.json';cache=sc.get_cache(m.sha(manifest));base=Path(m.rd(sc.BASE/'COPY_CLOSEOUT.json')['destination'])
  for pin in m.rd(manifest)['files']:
   sid=pin['sample_id']
   if sid not in wanted:continue
   part,row=wanted[sid];assert row['native_input_SHA256']==pin['native_input_SHA256']
   path=base/pin['relative_path'];v=cache[sid];st=path.stat()
   assert [st.st_size,st.st_mtime_ns,st.st_ino]==v['verified']['signature'][:3] and pin['shape'][0]==64
   spans[sid]=[(a-row['origin'],b-row['origin'])for a,b in select_retained(row['all_spans'],row['retained_original_step_ids'])]
   sources[sid]=(path,v['data_offset'],pin['shape'][1])
 else:
  for oldpart in ('train','val','test'):
   old=bank(dom,oldpart)
   for off,origin,ss,h,slots,ids in old.history:
    sid=str(old.keys[slots.start]).rsplit(':',1)[0]
    if sid not in wanted:continue
    assert sid not in spans and list(ids)==wanted[sid][1]['retained_original_step_ids']
    spans[sid]=[(a-origin,b-origin)for a,b in select_retained(ss,ids)]
    sources[sid]=(oldpart,off)
 assert set(spans)==set(wanted)
 tasks=[]
 for part in parts:
  d=m.Dataset(dom,part);lens=[];off=0
  for row in d.records:
   sid=row['sample_id'];ss=spans[sid];assert all(0<=a<b for a,b in ss)
   tasks.append((part,sid,off));lens.extend(b-a for a,b in ss);off+=sum(b-a for a,b in ss)
  packs[part]=Pack(d,lens,folder)
 needed=sum(int(p.end[-1]) for p in packs.values())*WIDTH*2
 status(phase='packing',needed=needed)
 resume=int(os.environ['N_READY']) if parts==['train','val'] else 0
 assert shutil.disk_usage(folder).free>needed*(64-resume)/64+6*2**30
 def one(task):
  part,sid,out=task
  if time.time()>deadline-95:raise TimeoutError
  if dom=='Science':
   path,header,stride=sources[sid];start=header+layer*stride*10240;assert spans[sid][-1][1]<=stride
  else:
   op,i=sources[sid];path,header=files[op];start=header+i*10240
  ss=spans[sid];limit=ss[-1][1];cursor=0
  with open(path,'rb',buffering=0)as f:
   for a in range(0,limit,1024):
    b=min(a+1024,limit);buf=os.pread(f.fileno(),(b-a)*10240,start+a*10240);assert len(buf)==(b-a)*10240
    for u,v in ss:
     lo,hi=max(a,u),min(b,v)
     if hi>lo:
      z=memoryview(buf)[(lo-a)*10240:(hi-a)*10240]
      assert os.pwrite(handles[part],z,(out+cursor)*10240)==len(z)
      cursor+=hi-lo
  assert cursor==sum(v-u for u,v in ss)
 with ThreadPoolExecutor(18)as pool:
  for layer in range(64):
   files={};handles={}
   if dom!='Science':
    for op in ('train','val','test'):
     old=bank(dom,op);name=f'layer_{layer+1:02d}/reasoning_answer.bf16.npy';path=old.root/name
     pin=old.receipt['files'][name];assert pin['layer']==layer+1 and pin['bytes']==path.stat().st_size
     a=np.load(path,mmap_mode='r',allow_pickle=False);assert a.shape==(old.receipt['tokens'],5120) and a.dtype==np.dtype('<u2') and a.flags.c_contiguous
     files[op]=path,a.offset;del a
   if layer>=resume:
    for part in parts:handles[part]=os.open(folder/(part+str(layer)+'.official'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    list(pool.map(one,tasks))
   for part,p in packs.items():
    path=folder/(part+str(layer)+'.bin')
    if layer>=resume:
     os.close(handles[part]);path.with_suffix('.official').replace(path)
    assert path.stat().st_size==int(p.end[-1])*10240
    z=np.memmap(path,dtype=np.uint16,mode='c',shape=(int(p.end[-1]),5120));z._mmap.madvise(mmap.MADV_RANDOM)
    p.layers.append(torch.from_numpy(z.view(np.int16)).view(torch.bfloat16))
   status(phase='packing',layer=layer+1)
 for part,p in packs.items():
  p.fds=np.array([os.open(folder/(part+str(l)+'.bin'),os.O_RDONLY)for l in range(64)],dtype=np.int32);p.checked=False
 return [packs[p] for p in parts]
import ctypes,subprocess
lib='/tmp/concat_read.so'
subprocess.run(['gcc','-shared','-O3','-fopenmp','-fPIC','-x','c','-','-o',lib],input=b"""
#include <unistd.h>
#include <stdint.h>
int fetch(int *fds, long *off,long *len,long *starts,int n,long tot,char *out){
 int bad=0;
 #pragma omp parallel for num_threads(24) schedule(dynamic,4) reduction(+:bad)
 for(int x=0;x<n*64;x++){
   int l=x/n,i=x%n;
   long bytes=len[i]*10240L;
   if(pread(fds[l],out+(tot*l+starts[i])*10240L,bytes,off[i]*10240L)!=bytes)bad++;
 }
 return bad;
}
""",check=True)
fetch=ctypes.CDLL(lib).fetch
fetch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_long,ctypes.c_void_p]
def batch_read(data,j):
 ln=data.lens[j].astype(np.int64);start=np.r_[0,np.cumsum(ln)].astype(np.int64);off=data.end[j].astype(np.int64)
 z=torch.empty((64,int(start[-1]),5120),dtype=torch.bfloat16,pin_memory=True)
 assert fetch(data.fds.ctypes.data,off.ctypes.data,ln.ctypes.data,start.ctypes.data,len(j),int(start[-1]),z.data_ptr())==0
 if not data.checked:
  for l in range(64):
   assert torch.equal(z[l,:ln[0]].view(torch.int16),data.layers[l][off[0]:off[0]+ln[0]].view(torch.int16))
  data.checked=True
 return z,ln,start

def batches(net,k,data,order,train):
 for lo in range(0,len(order),4):
  j=order[lo:lo+4];z,ln,offs=batch_read(data,j)
  x=z.cuda(non_blocking=True).permute(1,0,2).flatten(1).float()
  results=[]
  for a,b in zip(offs[:-1],offs[1:]):
   mask=torch.ones((1,int(b-a)),dtype=torch.long,device=x.device)
   results.append(net._compute_tensors({'claims':[mask]},x[a:b].unsqueeze(0),mask).reshape(1))
  yield j,torch.cat(results)
  del x,z,results
def predict(net,k,data):
 net.eval();v=np.full(len(data.d.y),np.nan)
 with torch.no_grad():
  for j,x in batches(net,k,data,np.arange(len(v) if k=='ReProbe' else len(data.tr)-1),False):
   v[j]=(x if k=='RSP' else (-x if k=='ReProbe' else x).sigmoid()).cpu().numpy()
 assert np.isfinite(v).all()
 return v
def snap(f,k,d,v):
 t=f.with_suffix('.tmp')
 with t.open('wb') as h:np.savez(h,position_id=d.keys,y=labels(d,k),score=v)
 t.replace(f)
def fit(k,i,tr,va):
 out=root/k/str(i);out.mkdir(parents=True,exist_ok=True)
 if (out/'DONE.json').exists():return
 torch.manual_seed(42);rng=np.random.default_rng(42)
 rec=recipes[k];net=make(k,WIDTH).cuda()
 if k=='ReProbe':
  decay=[];nd=[]
  for name,p in net.named_parameters():(nd if name.endswith('bias') or p.ndim==1 else decay).append(p)
  groups=[dict(params=decay),dict(params=nd,weight_decay=0.)]
 else:groups=net.parameters()
 opt=torch.optim.AdamW(groups,lr=rec['lr'],weight_decay=rec['weight_decay'],fused=True)
 y=torch.tensor(labels(tr.d,k),device='cuda',dtype=torch.float32)
 size=len(y) if k=='ReProbe' else len(tr.tr)-1
 bs=rec['batch'];nb=math.ceil(size/bs);total=rec['epochs']*nb;warm=math.ceil(total*rec['warmup'])
 best=None;updates=0;order=None;last=time.time()
 if (out/'resume.pt').exists():
  obj=torch.load(out/'resume.pt',weights_only=False,map_location='cpu');net.load_state_dict(obj['model']);opt.load_state_dict(obj['opt']);rng.bit_generator.state=obj['rng'];torch.cuda.set_rng_state(obj['cuda']);torch.set_rng_state(obj['cpu']);order=obj['order'];updates=obj['updates'];best=obj['best'];del obj
  if best:
   import shutil
   local=Path('/tmp')/(dom+tag+k+'.pt');shutil.copyfile(out/'best.pt',local)
 status(k=k,i=i,u=updates,total=total)
 while updates<total:
  ep,b=divmod(updates,nb)
  if b==0:order=rng.permutation(size)
  ids=order[b*bs:(b+1)*bs]
  net.train();opt.zero_grad(set_to_none=True)
  den=len(ids) if k=='ReProbe' else np.diff(tr.tr)[ids].sum()
  for ix,v in batches(net,k,tr,ids,True):
   if k=='ReProbe':loss=F.binary_cross_entropy_with_logits(v,1-y[ix],pos_weight=v.new_tensor(3.),reduction='sum')
   elif k=='RSP':loss=F.binary_cross_entropy(v,y[ix],reduction='sum')
   else:loss=F.binary_cross_entropy_with_logits(v,y[ix],reduction='sum')
   (loss/int(den)).backward()
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
  t=(updates-warm)/max(1,total-warm)
  fac=(updates+1)/warm if updates<warm else (1-t if k=='ReProbe' else .5*(1+math.cos(math.pi*t)) if k=='InternalMonologue' else 1.)
  for group in opt.param_groups:group['lr']=fac*rec['lr']
  opt.step();updates+=1
  if updates%50==1:status(phase='fit',u=updates,total=total)
  if b+1==nb or k=='InternalMonologue' and (b+1)%math.ceil(nb/4)==0:
   v=predict(net,k,va);a=metrics(labels(va.d,k),v)
   if best is None or rank(a)>rank(best['metrics']):
    best=dict(layer=i,epoch=ep+1,update=updates,metrics=a)
    local=Path('/tmp')/(dom+tag+k+'.pt');torch.save(net.state_dict(),local)
    snap(out/'val.npz',k,va.d,v)
   status(k=k,i=i,u=updates,total=total)
  if time.time()>deadline-180 or time.time()-last>240:
   if best and local.exists():copybest(local,out)
   torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),updates=updates,order=order,best=best,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),rng=rng.bit_generator.state),out/'tmp.pt')
   (out/'tmp.pt').replace(out/'resume.pt');last=time.time()
   if last>deadline-180:sys.exit(0)
 best.update(checkpoint_SHA256=m.sha(local),VAL_SHA256=m.sha(out/'val.npz'))
 with (out.parent/'publish.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  others=[m.rd(z) for z in out.parent.glob('*/DONE.json')]
  if not others or rank(best['metrics'])>=max(rank(z['metrics']) for z in others):
   copybest(local,out)
   assert m.sha(out/'best.pt')==best['checkpoint_SHA256']
  save(out/'DONE.json',best)
  for z in others:
   old=out.parent/str(z['layer'])/'best.pt'
   if old.is_file() and rank(z['metrics'])<rank(best['metrics']) and old.stat().st_size>0 and (out/'best.pt').exists():
    assert old.resolve().parent.parent==out.parent.resolve()
    old.unlink()
def rank(a):return a['AUROC'],a['AP'],-a['BCE']
def copybest(f,d):
 import shutil
 shutil.copyfile(f,d/'best.tmp');(d/'best.tmp').replace(d/'best.pt')

def verify(f,d,k):
 with np.load(f,allow_pickle=False) as z:
  assert np.array_equal(z['position_id'],d.keys) and np.array_equal(z['y'],labels(d,k)) and len(set(d.keys))==len(d.keys)
  return z['score'],metrics(z['y'],z['score'])
def finish(k):
 dest=root/k
 if (dest/'accepted.json').exists():return
 va=m.Dataset(dom,'val');te=m.Dataset(dom,'test');tr=m.Dataset(dom,'train')
 assert not (set(va.group)&set(te.group) or set(tr.group)&set(te.group) or set(tr.group)&set(va.group))
 rows=[]
 for i in ['concat_1_64']:
  out=dest/str(i);z=m.rd(out/'DONE.json')
  assert z['layer']==i and z['VAL_SHA256']==m.sha(out/'val.npz')
  v,a=verify(out/'val.npz',va,k);assert rank(a)==rank(z['metrics']);rows.append(z)
 best=max(rows,key=lambda z:rank(z['metrics']))
 i=best['layer'];out=dest/str(i);assert best['checkpoint_SHA256']==m.sha(out/'best.pt')
 v,_=verify(out/'val.npz',va,k);t=threshold(labels(va,k),v)
 save(dest/'frozen.json',dict(best=best,threshold=t))
 if not (dest/'test.npz').exists():
  d,=load(['test'],folder)
  net=make(k,WIDTH);net.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True));net.cuda()
  (dest/'TEST_STARTED').open('x').close();v=predict(net,k,d);snap(dest/'test.npz',k,te,v)
 score,a=verify(dest/'test.npz',te,k)
 y=labels(te,k);neg=np.sort(score[y==0]);pos=score[y==1]
 assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-a['AUROC'])<1e-10
 a.update(operating(y,score,t['value']))
 save(dest/'accepted.json',dict(domain=dom,method=k,level=recipes[k]['level'],model='qwen3_8_27b',selection=best,threshold=t,positions=len(y),metrics=a,split_seed=43,training_seed=42,prediction_SHA256=m.sha(dest/'test.npz'),checks=dict(IDs_labels_complete_unique=True,all_eligible_saved_VAL_verified=True,independent_float64_rank_AUROC=True,additional_model_replay='WAIVED',new_TEST_inference=0),candidates=rows))

if __name__=='__main__':
 root.mkdir(exist_ok=True,parents=True)
 lock=(root/'fit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 m.setup();torch.set_num_threads(2)
 k='ReProbe';i='concat_1_64'
 if not (root/k/i/'DONE.json').exists():
  with __import__('contextlib').nullcontext(os.environ['PACK_DIR']) as tmp:
   tr,va=load(['train','val'],Path(tmp))
   fit(k,i,tr,va)
   for pack in (tr,va):
    for fd in pack.fds:os.close(int(fd))
   del pack,tr,va
   assert (root/k/i/'DONE.json').is_file()
   for l in range(64):
    for p in ['train','val']:
     cache=Path(tmp)/(p+str(l)+'.bin')
     assert cache.resolve().parent==Path(tmp) and Path(tmp).parent==Path('/tmp')
     cache.unlink()
 if time.time()<deadline-180:
  with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
   folder=Path(tmp)
   finish(k)
