from worker import *
from torch import nn
from torch.nn import functional as F
from state_model import StateModel
from sklearn.metrics import average_precision_score
def block(rows,ids):
 xs=[rows[i]for i in ids]
 return torch.cat(xs),tuple(map(len,xs))
class Events(StateModel):
 def __init__(self,k):super().__init__(5120)
 def forward(self,b):return self.forward_batch(*b)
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
 torch.manual_seed(42)
 net=Events(None)
 e=torch.randn(7,5120)
 assert net.memory_weight.count_nonzero()==0
 with torch.no_grad():
  first=net((e,(4,3)))[:,0]
  net.memory_weight.normal_(0,0.004)
  v0=net.forward_batch_events(e,(4,3))
  prior=torch.stack([e[start:i].mean(0) if start<i else torch.zeros_like(e[0]) for start,end in [(0,4),(4,7)] for i in range(start,end)])
  ref=torch.sigmoid(torch.cat([net.recovery(e),net.reentry(e)],1)+F.linear(prior,net.memory_weight))
  torch.testing.assert_close(v0[:,2:].to(ref),ref,atol=1e-5,rtol=1e-5)
  torch.testing.assert_close(v0[:,0],first)
 v=net((e,(4,3)))
 torch.testing.assert_close(v,torch.cat([net((e[:4],(4,))),net((e[4:],(3,)))]))
 v[:,1].sum().backward()
 assert net.memory_weight.grad.abs().sum(1).min()>0
 assert net.step.weight.grad.abs().max()==0
 from types import SimpleNamespace
 d=SimpleNamespace(records=[dict(retained_original_step_ids=list(range(n)))for n in [1,3]],y=[1,0,1,0],c=[1,0,1,0])
 assert abs(weighted(d,np.array([[.9,0],[.4,0],[.4,0],[.4,0]]),True)['mean_AUROC']-.75)<1e-9
 print('POSITION_TIES_AND_STOPGRAD_PASS')
