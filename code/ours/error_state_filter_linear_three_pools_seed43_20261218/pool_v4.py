"""Three independent linear attention distributions. Project before summing by linearity."""
import torch,numpy as np
from torch import nn
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        self.att=nn.Parameter(torch.zeros(3,width))

    def logits(self,tokens,lens):
        sizes=torch.as_tensor(lens,device=tokens.device)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        heads=(self.step,self.recovery,self.reentry)
        W=torch.cat([self.att]+[h.weight for h in heads])
        bias=torch.cat([h.bias for h in heads])
        s,v=torch.nn.functional.linear(tokens.float(),W).chunk(2,dim=1)
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        peak=torch.segment_reduce(s.detach(),'max',lengths=sizes)
        a=(s-peak[ids]).exp()
        return reduce(a*v)/reduce(a)+bias

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths)
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
