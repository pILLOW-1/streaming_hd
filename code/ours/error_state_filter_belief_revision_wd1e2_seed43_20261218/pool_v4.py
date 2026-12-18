"""Revise history before the event transition."""
import numpy as np
import torch
from state_model import StateModel
from revision import _NativeFilter,native_kernel
from torch.nn import functional as F

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        with torch.random.fork_rng(devices=[]):
            self.evidence=torch.nn.Linear(width,2)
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

def reference(z,splits):
    result=[]
    for row in z.split(splits):
        b=z.new_tensor([1.,0.,0.])
        for x in row:
            q,rho,eta=x[:3].sigmoid().unbind()
            gate=q.detach()
            bias=torch.cat((x.new_zeros(1),x[3:]))
            w=b*(bias-bias[b>0].max()).exp()
            clean,u,r=w.div(w.sum()).unbind()
            p=gate+(1-gate)*(u*(1-rho)+r*eta)
            omega=(1-gate)*(u*rho+r*(1-eta))
            b=torch.stack(((1-gate)*clean,p,omega))
            result.append(torch.stack((q,p,rho,eta)))
    return torch.stack(result)

def corrected(z,splits):
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return reference(z.double(),splits).to(z)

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
