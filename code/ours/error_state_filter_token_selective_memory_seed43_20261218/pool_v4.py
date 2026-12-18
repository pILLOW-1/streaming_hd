"""Two scalar-gated vector memories, evaluated via exact projection and affine scans."""
import math, torch,numpy as np
from torch import nn
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        self.gates=nn.Linear(width,2)
        nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias,-math.log(128.))

    def logits(self,tokens,lens,splits):
        sizes=torch.tensor(lens,device=tokens.device)
        ends=sizes.cumsum(0)-1
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        heads=(self.step,self.recovery,self.reentry)
        W=torch.cat([h.weight for h in heads]+[self.gates.weight])
        raw=nn.functional.linear(tokens.to(W.dtype),W)
        pos=(torch.arange(len(tokens),device=tokens.device)-(ends-sizes+1)[ids]).double()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()
        sm=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        step=sm(w*raw[:,0])/sm(w)
        z=(raw[:,3:]+self.gates.bias).double()
        logkeep=nn.functional.logsigmoid(-z)
        cum=logkeep.cumsum(0)
        within=(cum[ends][ids]-cum).exp()
        b=sm(z.sigmoid()*within*raw[:,1:3])
        a=sm(logkeep).exp()
        start=torch.tensor(np.cumsum((0,)+tuple(splits[:-1])),device=tokens.device)
        a=a.index_fill(0,start,0.)
        k=1
        while k<max(splits):
            b=torch.cat((b[:k],b[k:]+a[k:]*b[:-k]))
            a=torch.cat((a[:k],a[k:]*a[:-k]))
            k*=2
        return torch.cat((step[:,None],b),1).to(W.dtype)+torch.cat([h.bias for h in heads])

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
