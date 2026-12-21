import os,sys,time,json,hashlib,random,math
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from metrics import metrics
from feature_inputs import Inputs,HERE,m
R=Path('/workspace/qwen_relation/results')/HERE.name
deadline=json.loads((R/'BUDGET.json').read_text())['deadline']
torch.set_num_threads(1)
def write(p,d):
 t=p.with_suffix('.part');t.write_text(json.dumps(d,allow_nan=False));t.replace(p)
def dump(p,d):
 t=p.with_suffix('.part');torch.save(d,t);t.replace(p)
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.fc=nn.Linear(10240,128);self.last=nn.Linear(128,1);self.prior=nn.Parameter(torch.zeros(2))
 def forward(self,x,seq,pos,starts,n):
  a,b=self.fc.weight.chunk(2,1)
  u=F.linear(x,a,self.fc.bias)
  v=F.linear(x,b)
  def past(z):
   c=F.pad(z.cumsum(0),(0,0,1,0))
   return c[:-1]-c[starts][seq]
  h=u+past(v)/pos.clamp_min(1)[:,None]
  d=self.last(F.gelu(h))
  return (d+past(d)).flatten()+(self.prior[0]+self.prior[1]*n.float().log())[seq]
class Pack:
 def __init__(self,x,k):
  d=x.data[k];rows=x.rows[k]
  self.ids=np.array(d.keys);self.y=np.array(d.y,dtype=np.float32)
  assert list(d.keys)==[r['sample_id']+':'+str(i) for r in d.records for i in r['retained_original_step_ids']]
  assert np.array_equal(self.y,[v for r in d.records for v in r['step_hallucination']])
  self.n=np.array([n for z,l in rows for n in l]);self.end=np.r_[0,self.n.cumsum()]
  self.t=np.r_[0,np.cumsum([len(l)for z,l in rows])]
  assert self.n.min()>0 and len(self.n)==len(self.y)
  device='cuda' if self.end[-1]*10240<torch.cuda.mem_get_info()[0]-4e9 else 'cpu'
  self.x=torch.empty((self.end[-1],5120),dtype=torch.bfloat16,device=device)
  for j,(z,l) in enumerate(rows):
   self.x[self.end[self.t[j]]:self.end[self.t[j+1]]].copy_(z);rows[j]=None
  print('PACK',k,device,self.x.shape,flush=True)
 def batches(self,rng=None):
  if rng is None:yield np.arange(len(self.y));return
  batch=[]
  for j in rng.permutation(len(self.t)-1):
   batch.extend(range(self.t[j],self.t[j+1]))
   if len(batch)>=256:yield np.array(batch);batch=[]
  if batch:yield np.array(batch)
 def micro(self,ix):
  # Keep each step intact. Reset segmented prefix sums at step boundaries.
  while len(ix):
   count=max(1,np.searchsorted(self.n[ix].cumsum(),16384,side='right'))
   ids,ix=ix[:count],ix[count:]
   n=self.n[ids];st=n.cumsum()-n
   s=np.repeat(np.arange(len(ids)),n);p=np.arange(len(s))-st[s]
   z=self.x[torch.as_tensor(self.end[ids][s]+p,device=self.x.device)].cuda().float()
   yield ids,z,*(torch.as_tensor(v,device='cuda') for v in [s,p,st,n,self.y[ids]])
@torch.no_grad()
def evaluate(net,data,path):
 net.eval();out=np.full(len(data.y),np.nan)
 for ids,x,s,p,st,n,y in data.micro(np.arange(len(out))):
  out[ids]=net(x,s,p,st,n)[st+n-1].double().sigmoid().cpu().numpy()
 a=metrics(data.y,out)
 if path:
  with path.open('xb') as f:np.savez(f,position_id=data.ids,y=data.y,score=out)
  verify(path,data,a)
 return a,out
def verify(path,d,a):
 with np.load(path) as v:
  assert len(set(d.ids))==len(d.ids) and np.array_equal(v['position_id'],d.ids) and np.array_equal(v['y'],d.y)
  assert metrics(v['y'],v['score'])==a
def rank(a):return a['AUROC'],a['AP'],-a['BCE']
def fit(dom,i,root):
 torch.manual_seed(42);rng=np.random.default_rng(42)
 net=Net().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
 data=Inputs(dom,i,['train','val']);tr=Pack(data,'train');val=Pack(data,'val')
 best=None;history=[];path=root/'resume.pt'
 if path.exists():
  z=torch.load(path,weights_only=False);net.load_state_dict(z['model']);opt.load_state_dict(z['opt']);rng.bit_generator.state=z['rng'];best=z['best'];history=z['history']
 for ep in range(len(history)+1,101):
  net.train()
  for ix in tr.batches(rng):
   opt.zero_grad(set_to_none=True)
   for ids,x,s,p,st,n,y in tr.micro(ix):
    logits=net(x,s,p,st,n)
    loss=F.binary_cross_entropy_with_logits(logits,y[s],reduction='none')
    (loss/n[s]).sum().div(len(ix)).backward()
   opt.step()
  a,v=evaluate(net,val,None);history.append(a)
  if best is None or rank(a)>rank(best['val']):
   best=dict(layer=i,epoch=ep,val=a)
   dump(root/'best.pt',net.state_dict())
   np.savez(root/'val.npz',position_id=val.ids,y=val.y,score=v)
  print('EPOCH',ep,a['AUROC'],time.time(),flush=True)
  if ep-best['epoch']>=10 or ep==100:break
  if time.time()>deadline-145 or ep%5==0:
   dump(path,dict(model=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,best=best,history=history))
   if time.time()>deadline-145:sys.exit(42)
 verify(root/'val.npz',val,best['val'])
 write(root/'done.json',dict(**best,history=history,sha=m.sha(root/'best.pt')))
def test(dom,base):
 candidates=[json.loads((base/str(i)/'done.json').read_text()) for i in [dict(Logic=48,Factuality=47,Science=47)[dom]]]
 for i,z in enumerate(candidates,candidates[0]['layer']):
  assert i==z['layer']
  with np.load(base/str(i)/'val.npz') as f:assert metrics(f['y'],f['score'])==z['val']
 best=max(candidates,key=lambda z:rank(z['val']));i=best['layer']
 path=base/str(i)/'best.pt';assert m.sha(path)==best['sha']
 write(base/'frozen.json',best)
 net=Net().cuda();net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
 d=Pack(Inputs(dom,i,['test']),'test')
 (base/'test_once').touch(exist_ok=False)
 a,_=evaluate(net,d,base/'test.npz')
 write(base/'result.json',dict(domain=dom,layer=i,epoch=best['epoch'],val=best['val'],test=a,count=len(d.y),sha=m.sha(base/'test.npz'),candidates=1))
if __name__=='__main__':
 dom,i=sys.argv[1:];base=R/dom
 if i=='test':test(dom,base)
 else:fit(dom,int(i),base/i)
