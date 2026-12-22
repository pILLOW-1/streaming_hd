import os,time,json,sys,math,hashlib,fcntl,gc,resource
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import make
from metrics import metrics,threshold,operating
from feature_inputs import Inputs,HERE,m
R=Path('/workspace/qwen_relation/results')/HERE.name
deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
recipes=json.loads((HERE/'recipes.json').read_text())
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
class Pack:
 def __init__(self,x,s):
  self.d=x.data[s];self.lens=np.array([n for z,ns in x.rows[s] for n in ns]);self.end=np.r_[0,np.cumsum(self.lens)]
  self.tr=np.r_[0,np.cumsum([len(ns)for z,ns in x.rows[s]])]
  assert self.tr[-1]==len(self.d.y)
  if self.end[-1]<700000:self.z=torch.empty((self.end[-1],5120),dtype=torch.bfloat16,device='cuda')
  else:
   import tempfile
   fd,path=tempfile.mkstemp(dir='/tmp');os.close(fd)
   self.z=torch.from_file(path,shared=True,size=int(self.end[-1])*5120,dtype=torch.bfloat16).view(-1,5120)
   os.unlink(path)
  for i,(z,ns) in enumerate(x.rows[s]):self.z[self.end[self.tr[i]]:self.end[self.tr[i+1]]].copy_(z);x.rows[s][i]=None
  x.rows[s].clear()
  self.b=self.z[torch.as_tensor(self.end[1:]-1,device=self.z.device)].cuda()
 def gather(self,ix):
  return self.z[torch.as_tensor(ix,device=self.z.device)].cuda().float()
def rsp(net,x,n):
 h=torch.cat([F.pad(q[:-1],(0,0,1,0))for q in x.split(n)])
 z=torch.cat([h,x],1)
 a=net.break_head(z).flatten().sigmoid();b=net.repair_head(z).flatten().sigmoid()
 # Parallel prefix products of affine maps. Reset at each trajectory.
 c=1-a-b;starts=torch.as_tensor(np.r_[0,np.cumsum(n)[:-1]],device=x.device)
 c=c.index_fill(0,starts,0.);j=1
 while j<max(n):
  a,c=torch.cat((a[:j],a[j:]+c[j:]*a[:-j])),torch.cat((c[:j],c[j:]*c[:-j]))
  j*=2
 return a.clamp(0,1)
def mim(net,x,ln,n):
 z=net.map(x)
 ix=torch.as_tensor(np.repeat(np.arange(len(ln)),ln),device=z.device)[:,None].expand_as(z)
 a=z.new_full((len(ln),256),-float('inf')).scatter_reduce_(0,ix,z,'amax',include_self=False)
 v=torch.cat([q.cummax(0).values for q in a.split(n)])
 return net.readout(v).flatten()
def batches(net,k,data,order,train):
 if k=='ReProbe':
  ii=order[np.argsort(data.lens[order],kind='stable')]
  start=0
  while start<len(ii):
   end=start+1
   while end<len(ii) and (end-start+1)*data.lens[ii[end]]<=8192 and data.lens[ii[end]]<=max(2*data.lens[ii[start]],32):end+=1
   j=ii[start:end];ln=data.lens[j];pos=np.arange(ln.max())[None,:];mask=pos<ln[:,None]
   ix=np.where(mask,data.end[j,None]+pos,0)
   yield j,net(data.gather(ix),torch.as_tensor(mask,device='cuda'))
   start=end
 else:
  start=0
  while start<len(order):
   end=start+1
   if k=='RSP':end=len(order)
   else:
    tot=0
    for h in range(start,len(order)):
     i=order[h];tot+=data.end[data.tr[i+1]]-data.end[data.tr[i]]
     if h>start and tot>22000:break
     end=h+1
   ids=order[start:end];n=np.diff(data.tr)[ids].tolist()
   j=np.concatenate([np.arange(data.tr[i],data.tr[i+1]) for i in ids])
   if k=='RSP':v=rsp(net,data.b[j].float(),n)
   else:
    ix=np.concatenate([np.arange(data.end[data.tr[i]],data.end[data.tr[i+1]]) for i in ids])
    v=mim(net,data.gather(ix),data.lens[j],n)
   yield j,v
   start=end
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
 rec=recipes[k];net=make(k,5120).cuda()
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
   if k=='ReProbe':
    loss=loss+int(den)*net.aux(y[ix],y[ids])
   elif k=='RSP':loss=F.binary_cross_entropy(v,y[ix],reduction='sum')
   else:loss=F.binary_cross_entropy_with_logits(v,y[ix],reduction='sum')
   (loss/int(den)).backward()
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
  t=(updates-warm)/max(1,total-warm)
  fac=(updates+1)/warm if updates<warm else (1-t if k=='ReProbe' else .5*(1+math.cos(math.pi*t)) if k=='InternalMonologue' else 1.)
  for group in opt.param_groups:group['lr']=fac*rec['lr']
  opt.step();updates+=1
  if b+1==nb or k=='InternalMonologue' and (b+1)%math.ceil(nb/4)==0:
   v=predict(net,k,va);a=metrics(labels(va.d,k),v)
   if best is None or rank(a)>rank(best['metrics']):
    best=dict(layer=i,epoch=ep+1,update=updates,metrics=a)
    local=Path('/tmp')/(dom+tag+k+'.pt');torch.save(net.state_dict(),local)
    snap(out/'val.npz',k,va.d,v)
   status(k=k,i=i,u=updates,total=total)
  if time.time()>deadline-155 or time.time()-last>240:
   if best and local.exists():copybest(local,out)
   torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),updates=updates,order=order,best=best,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state(),rng=rng.bit_generator.state),out/'tmp.pt')
   (out/'tmp.pt').replace(out/'resume.pt');last=time.time()
   if last>deadline-155:sys.exit(0)
 copybest(local,out)
 best.update(checkpoint_SHA256=m.sha(out/'best.pt'),VAL_SHA256=m.sha(out/'val.npz'))
 save(out/'DONE.json',best)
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
 for i in range(1,65):
  out=dest/str(i);z=m.rd(out/'DONE.json')
  assert z['layer']==i and z['VAL_SHA256']==m.sha(out/'val.npz')
  v,a=verify(out/'val.npz',va,k);assert rank(a)==rank(z['metrics']);rows.append(z)
 best=max(rows,key=lambda z:rank(z['metrics']))
 i=best['layer'];out=dest/str(i);assert best['checkpoint_SHA256']==m.sha(out/'best.pt')
 v,_=verify(out/'val.npz',va,k);t=threshold(labels(va,k),v)
 save(dest/'frozen.json',dict(best=best,threshold=t))
 if not (dest/'test.npz').exists():
  x=Inputs(dom,i,['test']);d=Pack(x,'test')
  net=make(k,5120);net.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True));net.cuda()
  (dest/'TEST_STARTED').open('x').close();v=predict(net,k,d);snap(dest/'test.npz',k,te,v)
 score,a=verify(dest/'test.npz',te,k)
 y=labels(te,k);neg=np.sort(score[y==0]);pos=score[y==1]
 assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-a['AUROC'])<1e-10
 a.update(operating(y,score,t['value']))
 save(dest/'accepted.json',dict(domain=dom,method=k,level=recipes[k]['level'],model='qwen3_8_27b',selection=best,threshold=t,positions=len(y),metrics=a,split_seed=43,training_seed=42,prediction_SHA256=m.sha(dest/'test.npz'),checks=dict(IDs_labels_complete_unique=True,all_eligible_saved_VAL_verified=True,independent_float64_rank_AUROC=True,additional_model_replay='WAIVED',new_TEST_inference=0),candidates=rows))
def run():
 m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
 if tag.startswith('final'):
  finish(sys.argv[3]);return
 for i in range(1,65):
  if time.time()>deadline-180:return
  try:(root/f'claim{i}').mkdir()
  except FileExistsError:continue
  save(root/f'claim{i}/owner.json',dict(tag=tag))
  status(i=i,k='read')
  x=Inputs(dom,i,['train','val']);save(root/f'claim{i}/source.json',x.proof)
  tr=Pack(x,'train');va=Pack(x,'val')
  for k in ('RSP','InternalMonologue','ReProbe'):
   if time.time()>deadline-160:return
   fit(k,i,tr,va);gc.collect();torch.cuda.empty_cache()
  del x,tr,va
  gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run()
