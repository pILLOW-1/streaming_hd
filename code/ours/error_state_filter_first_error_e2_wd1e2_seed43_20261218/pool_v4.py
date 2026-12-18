"""Independent logits for training, original filter for inference."""
import numpy as np
import torch
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter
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
        heads=(self.step,self.recovery,self.reentry,self.first)
        return F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))

def direct_loss(z,y,c,splits):
    # Gold history selects only the supervised logit, never a state transition.
    starts=torch.as_tensor(np.repeat(np.cumsum((0,)+splits[:-1]),splits),device=z.device)
    prior=c.long().cumsum(0)-c.long()
    seen=prior>prior[starts]
    local=F.binary_cross_entropy_with_logits(torch.where(seen,z[:,0],z[:,3]),y.to(z))
    out=_NativeFilter.apply(z,splits) if native_kernel() is not None else torch_filter(z,splits)
    return local+F.binary_cross_entropy(out[:,1],c.to(z))

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    if model.training:return z
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
