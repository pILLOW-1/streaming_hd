"""Persistence evidence adjusts only the current output."""
import numpy as np
import torch
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        with torch.random.fork_rng(devices=[]):
            self.evidence=torch.nn.Linear(width,1)
        torch.nn.init.zeros_(self.evidence.weight)
        torch.nn.init.zeros_(self.evidence.bias)

    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        heads=(self.step,self.recovery,self.reentry,self.evidence)
        return F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))

def original(z,splits):
    raw=z[:,:3].contiguous()
    if native_kernel() is not None:return _NativeFilter.apply(raw,splits)
    return torch_filter(raw.to("cpu",torch.float64),splits).to(z)

def distribution(base,d):
    # Log-space normalization preserves structural zeros even for extreme evidence.
    q,p=base[:,:2].detach().double().T
    mass=torch.stack([q,(p-q).clamp_min(0),(1-p).clamp_min(0)],1)
    shift=torch.stack((torch.zeros_like(d),d,torch.zeros_like(d)),1)
    return (mass.log()+shift.double()).softmax(1)

def direct_loss(z,y,c,splits):
    out=original(z,splits)
    targets=torch.stack([y,c],1).to(z)
    fix=F.binary_cross_entropy(out[:,:2],targets,reduction="sum")/len(y)
    inherited=distribution(out,z[:,3])[:,1]
    aux=F.binary_cross_entropy(inherited,((1-y)*c).to(inherited))
    return fix+aux

def corrected(z,splits):
    out=original(z,splits)
    v=distribution(out,z[:,3])
    return torch.cat((v[:,:2].cumsum(1),out.double(),z[:,3:4].double()),1)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
