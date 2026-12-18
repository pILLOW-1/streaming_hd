from worker import *
from torch import nn
from torch.nn import functional as F
from state_model import StateModel
from sklearn.metrics import average_precision_score
def block(rows,ids):
 xs=[rows[i]for i in ids]
 return torch.cat(xs),tuple(map(len,xs))
from state_model import _NativeFilter,native_kernel,torch_filter
class Events(nn.Module):
 def __init__(self,k):
  super().__init__()
  def head():return nn.Sequential(nn.Linear(5120,512),nn.GELU(),nn.Linear(512,1))
  self.step=head();self.recovery=head();self.reentry=head()
 def forward(self,b):
  e,l=b
  z=torch.cat([h(e) for h in (self.step,self.recovery,self.reentry)],1)
  result=_NativeFilter.apply(z,l) if native_kernel() is not None else torch_filter(z.double(),l).to(z)
  return result[:,:2]
def weighted(d,pr,check=False):
 lengths=np.array([len(r['retained_original_step_ids'])for r in d.records])
 assert (lengths>0).all() and lengths.sum()==len(pr)
 w=np.ones(len(pr))
 assert np.allclose(np.add.reduceat(w,np.r_[0,lengths.cumsum()[:-1]]),lengths)
 out={}
 for name,target,v in [('step',d.y,pr[:,0]),('prefix',d.c,pr[:,:2].sum(1))]:
  y=np.asarray(target,bool)
  a=float(roc_auc_score(y,v,sample_weight=w))
  if check:
   neg=v[~y];order=neg.argsort();cs=np.r_[0.,w[~y][order].cumsum()];neg=neg[order]
   score=np.average((cs[neg.searchsorted(v[y],'left')]+cs[neg.searchsorted(v[y],'right')])/(2*cs[-1]),weights=w[y])
   assert abs(a-score)<1e-9
  out[name+'_AUROC']=a
  out[name+'_AP']=float(average_precision_score(y,v,sample_weight=w))
  out[name+'_BCE']=float(log_loss(y,v,sample_weight=w))
 for key in ['AUROC','AP','BCE']:out['mean_'+key]=(out['step_'+key]+out['prefix_'+key])/2
 return out
def gate():
 net=Events(None)
 assert sum(p.numel() for p in net.parameters())==7867395
 out=net((torch.randn(7,5120),(2,5)))
 assert (out[:,0]<=out[:,1]).all()
 out[:,1].sum().backward()
 assert not net.step[0].weight.grad.any() and net.recovery[0].weight.grad.any() and net.reentry[0].weight.grad.any()
