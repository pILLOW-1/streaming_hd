"""Step reads within-step absolute changes. Events read retained token prefix.."""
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
        diff=torch.empty_like(tokens,dtype=torch.float32)
        torch.sub(tokens[1:].float(),tokens[:-1].float(),out=diff[1:])
        diff.index_fill_(0,start,0.)
        d=reduce(diff.abs_().mul_(w))/reduce(w)
        del diff
        # Per-step sums, then transport them to each later boundary of the same trajectory.
        ends=sizes.cumsum(0)
        local=(.003*(torch.arange(len(tokens),device=tokens.device)+1-ends[ids]).float()).exp()[:,None]
        traj=torch.arange(len(splits),device=tokens.device).repeat_interleave(torch.as_tensor(splits,device=tokens.device),output_size=len(lens))
        lag=ends[:,None]-ends[None,:]
        valid=(lag>=0)&(traj[:,None]==traj[None,:])
        transport=(-.003*lag.float()).masked_fill(~valid,-torch.inf).exp()
        c=(transport@reduce(tokens.float()*local))/(transport@reduce(local))
        return torch.cat([self.step(e)+F.linear(d,self.u),self.recovery(c),self.reentry(c)],1)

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
