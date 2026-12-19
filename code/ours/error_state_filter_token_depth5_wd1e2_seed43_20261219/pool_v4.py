"""One transformer over five depths per token; Exp-3 over tokens."""
import numpy as np
import torch
from torch import nn
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(128)
        self.proj=nn.Linear(width,128)
        self.pos=nn.Parameter(torch.randn(5,128)*0.02)
        self.block=nn.TransformerEncoderLayer(128,4,256,dropout=0.,activation="gelu",batch_first=True)
    def encode(self,x):
        # [depth, token, generator width]; independent attention for each token.
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda):
            z=self.proj(x)
        z=z.transpose(0,1).float()+self.pos
        return self.block(z)[:,-1].contiguous()
    def logits(self,x,lens,splits):
        assert x.shape[0]==5 and sum(lens)==x.shape[1] and sum(splits)==len(lens)
        sizes=torch.as_tensor(lens,device=x.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=x.device).repeat_interleave(sizes,output_size=x.shape[1])
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(x.shape[1],device=x.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        weight=(3*pos).exp()[:,None]
        reduce=lambda z:torch.segment_reduce(z,'sum',lengths=sizes)
        features=torch.cat([self.encode(t) for t in x.split(8192,dim=1)])
        e=reduce(features*weight)/reduce(weight)
        return torch.cat([self.step(e),self.recovery(e),self.reentry(e)],1)

def corrected(z,splits):
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.double(),splits).to(z)

def direct_loss(z,y,c,splits):
    out=corrected(z,splits)
    from state_model import marginal_bce
    return marginal_bce(out[:,:2],y,c)


def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lens=[n for _,ls in chosen for n in ls]
    splits=tuple(len(ls) for _,ls in chosen)
    x=torch.empty((5,sum(lens),5120),dtype=torch.bfloat16,device='cuda')
    for l in range(5):
        a=0
        for xs,_ in chosen:
            t=xs[l]
            x[l,a:a+len(t)].copy_(torch.from_numpy(t.view(np.int16)).view(torch.bfloat16),non_blocking=True)
            a+=len(t)
        assert a==sum(lens)
    z=model.logits(x,lens,splits)
    return z if model.training else corrected(z,splits)
