"""Training-only batch-wide hard negative ranking."""
import numpy as np
import torch
from state_model import StateModel
from state_model import _NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(StateModel):
    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        heads=(self.step,self.recovery,self.reentry )
        return F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))

def hard_loss(z,y,c,splits):
    # TRAIN only. Include never-positive trajectories. A recovery does not reset eligibility.
    starts=np.cumsum([0,*splits[:-1]])
    cum=c.long().cumsum(0)
    offsets=torch.as_tensor(starts,device=z.device)
    baseline=F.pad(cum,(1,0))[offsets]
    clean=cum==baseline.repeat_interleave(torch.as_tensor(splits,device=z.device),output_size=len(y))
    pos=z[y==1,0]
    neg=z[clean & (y==0),0]
    if pos.numel()==0 or neg.numel()==0:
        return z[:,0].sum()*0.
    hard=neg.topk((neg.numel()+9)//10).values
    return F.softplus(hard[:,None]-pos[None,:]).mean()

def corrected(z,splits):
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.double(),splits).to(z)

def direct_loss(z,y,c,splits):
    out=corrected(z,splits)
    return F.binary_cross_entropy(out[:,:2],torch.stack([y,c],1).to(z),reduction='sum')/len(y) + hard_loss(z,y,c,splits)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
