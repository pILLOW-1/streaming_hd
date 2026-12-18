"""Weighted centered token variance for the Step logit only."""
import numpy as np
import torch
from state_model import StateModel
from state_model import _NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        self.u=torch.nn.Parameter(torch.zeros(1,width))

    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        residual=tokens.float()-e.index_select(0,ids)
        v=reduce(residual.square_().mul_(w))/reduce(w)
        return torch.cat([self.step(e)+F.linear(v,self.u),self.recovery(e),self.reentry(e)],1)

def corrected(z,splits):
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.double(),splits).to(z)

def direct_loss(z,y,c,splits):
    out=corrected(z,splits)
    return F.binary_cross_entropy(out[:,:2],torch.stack([y,c],1).to(z),reduction='sum')/len(y)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
