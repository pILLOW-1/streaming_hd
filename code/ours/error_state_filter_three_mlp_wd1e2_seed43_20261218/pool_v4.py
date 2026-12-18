"""Independent two-layer MLP heads on the fixed current-step representation."""
import numpy as np
import torch
from state_model import StateModel
from state_model import _NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        def head():
            return torch.nn.Sequential(torch.nn.Linear(width,512), torch.nn.GELU(), torch.nn.Linear(512,1))
        self.step=head()
        self.recovery=head()
        self.reentry=head()

    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        heads=(self.step,self.recovery,self.reentry )
        return torch.cat([h(e) for h in heads], dim=1)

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
    tokens=torch.from_numpy(bits.view(np.int16)).to(next(model.parameters()).device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
