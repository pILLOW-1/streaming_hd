"""Single-head residual self-attention, limited to the current retained step."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        self.qkv=nn.Linear(width,192,bias=False)
        self.out=nn.Linear(64,width,bias=False)
        nn.init.zeros_(self.out.weight)

    def logits(self,x,lens,splits):
        assert sum(lens)==len(x) and min(lens)>0 and sum(splits)==len(lens)
        x=x.float()
        sizes=torch.as_tensor(lens,device=x.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=x.device).repeat_interleave(sizes,output_size=len(x))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(x),device=x.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        weight=(3*pos).exp()[:,None]
        reduce=lambda z:torch.segment_reduce(z,'sum',lengths=sizes)
        mean=reduce(x*weight)/reduce(weight)
        qkv=self.qkv(x)
        buckets={}
        for i,n in enumerate(lens):
            buckets.setdefault((int(n)-1).bit_length() if n<2048 else -int(n),[]).append(i)
        pieces=[];order=[]
        for group in buckets.values():
            rows=torch.as_tensor(group,device=x.device)
            width=max(lens[i] for i in group)
            j=torch.arange(width,device=x.device)[None,:]
            valid=j<sizes[rows,None]
            loc=(start[rows,None]+j).masked_fill(~valid,0)
            a,b,v=qkv[loc].unsqueeze(1).chunk(3,-1)
            mask=valid[:,None,None,:] if any(lens[i]!=width for i in group) else None
            context=F.scaled_dot_product_attention(a,b,v,attn_mask=mask).squeeze(1)
            w=weight[loc]*valid[:,:,None]
            pieces.append((w*context).sum(1)/w.sum(1))
            order.extend(group)
        inverse=torch.as_tensor(np.argsort(order),device=x.device)
        # Exp-3 pooling commutes with the bias-free output projection.
        e=mean+self.out(torch.cat(pieces)[inverse])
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
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
