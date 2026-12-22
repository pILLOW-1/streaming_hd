import torch,numpy as np
from torch import nn
from state_model import _NativeFilter,native_kernel,torch_filter

class Detector(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.proj=nn.Linear(width,1536)
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(512,512),nn.GELU(),nn.Linear(512,1)) for _ in range(3)])

    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        x=nn.functional.linear(tokens,self.proj.weight.to(tokens.dtype),self.proj.bias.to(tokens.dtype))
        pooled=torch.segment_reduce(nn.functional.gelu(x).float(),'mean',lengths=sizes)
        return torch.cat([head(v) for head,v in zip(self.heads,pooled.chunk(3,dim=1))],dim=1)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.proj.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
