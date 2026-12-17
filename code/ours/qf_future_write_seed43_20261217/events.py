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
