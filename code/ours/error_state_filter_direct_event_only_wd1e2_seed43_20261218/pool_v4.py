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
        heads=(self.step,self.recovery,self.reentry)
        return F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))

def risk_masks(y,c,ends):
    u=torch.zeros_like(c)
    r=torch.zeros_like(c)
    for lo,hi in zip(ends[:-1],ends[1:]):
        prev=c[lo:hi-1]
        valid=1-y[lo+1:hi]
        u[lo+1:hi]=valid*prev
        r[lo+1:hi]=valid*(1-prev)*torch.cummax(prev,0).values
    return u,r

def direct_loss(z,y,c,u,r):
    targets=torch.stack([y,1-c,c],1)
    weights=torch.stack([torch.ones_like(y),u,r],1)
    return F.binary_cross_entropy_with_logits(z,targets,weight=weights,reduction='sum')/len(y)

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
