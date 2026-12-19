from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score,log_loss
from models import ReProbe
from state_model import _NativeFilter
from feature_inputs import m

def init(dom,cfg):
 global net,src,layer,root
 src=cfg['sources'][dom];layer=str(src['layer'])
 root=Path('/workspace/qwen_relation/results/qwen_paper_three_seed43_20261216/merged')/dom/'ReProbe'
 p=root/layer/'best.pt'
 assert m.sha(p)==src['checkpoint_SHA256']
 net=ReProbe(5120)
 net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
 net.requires_grad_(False).eval().cuda()
 print('Frozen ReProbe verified',dom,layer,flush=True)

class Collector:
 def __init__(self,dom,parts,data):
  self.cache={};self.todo=[];self.size=0
  for s in parts:
   d=data[s]
   assert list(d.keys)==[r['sample_id']+':'+str(i) for r in d.records for i in r['retained_original_step_ids']]
   if s=='train':continue
   f=root/layer/'val.npz' if s=='val' else root/'test.npz'
   assert m.sha(f)==src['VAL_SHA256' if s=='val' else 'test_sha']
   with np.load(f,allow_pickle=False) as a:
    assert np.array_equal(a['position_id'],d.keys) and np.array_equal(a['y'],d.y)
    q=a['score'];assert np.isfinite(q).all() and (q==q.astype('f')).all()
    pos=0
    for r in d.records:
     n=len(r['retained_original_step_ids'])
     self.cache[r['sample_id']]=torch.tensor(q[pos:pos+n],device='cuda',dtype=torch.float32)
     pos+=n
    assert pos==len(q)
  self.result={}
 def add(self,sid,v):
  self.todo.append((sid,*v));self.size+=len(v[0])
  if self.size>=32000:self.flush()
 @torch.no_grad()
 def flush(self):
  if not self.todo:return
  x=torch.cat([v for _,v,_ in self.todo]).cuda()
  ll=np.array([n for _,_,ns in self.todo for n in ns])
  ends=np.r_[0,ll.cumsum()];assert ends[-1]==len(x) and ll.min()>0
  ii=ll.argsort(kind='stable')
  e=torch.empty(len(ll),512,device='cuda')
  start=0
  while start<len(ii):
   end=start+1
   while end<len(ii) and (end-start+1)*ll[ii[end]]<=8192 and ll[ii[end]]<=max(32,2*ll[ii[start]]):end+=1
   j=ii[start:end];pos=np.arange(ll[j].max())[None,:]
   mask=pos<ll[j,None];ix=np.where(mask,ends[j,None]+pos,0)
   valid=torch.as_tensor(mask,device='cuda')
   z=net.encoder(net.projection(x[torch.as_tensor(ix,device='cuda')].float()),src_key_padding_mask=~valid)
   e[j]=(z*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
   start=end
  assert torch.isfinite(e).all()
  for (sid,_,ns),v in zip(self.todo,e.split([len(ns) for _,_,ns in self.todo])):
   q=self.cache[sid] if sid in self.cache else torch.sigmoid(-net.readout(v).flatten())
   assert len(q)==len(v)
   self.result[sid]=torch.cat((v,q[:,None]),1)
  self.todo.clear();self.size=0
 def finish(self):
  self.flush()
  assert set(self.cache)<=set(self.result)
  return self.result

def prepare(rows,q=None):return rows
def block(rows,ids):
 a=[rows[i] for i in ids]
 return torch.cat(a),tuple(map(len,a))
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.recovery=nn.Linear(512,1)
  self.reentry=nn.Linear(512,1)
 def forward(self,b):
  x,l=b
  e=x[:,:512];q=x[:,512:].double()
  z=torch.cat([q.logit(),self.recovery(e).double(),self.reentry(e).double()],1)
  p=_NativeFilter.apply(z,l)[:,1:2]
  return torch.cat([q,p],1)
def gate():
 a=Events('RPStage2')
 assert sum(x.numel() for x in a.parameters())==1026
 x=torch.randn(6,513);x[:,512]=torch.tensor([0.,1.,.3,.5,.4,.2])
 z=a((x,(3,3)))
 assert torch.equal(z[[0,3],0],z[[0,3],1]) and (z[:,1]>=z[:,0]-1e-12).all()
 z[:,1].sum().backward()
 assert all(torch.isfinite(p.grad).all() for p in a.parameters())
 print('GATE PASS',flush=True)
def rank(a):return a['prefix_AUROC'],a['prefix_AP'],-a['prefix_BCE']
def stats(d,pr):
 p=pr[:,0]+pr[:,1]
 a=m.a2.val_stats(d,pr)
 a.update(prefix_AP=float(average_precision_score(d.c,p)),prefix_BCE=float(log_loss(d.c,p,labels=[0,1])))
 return a
