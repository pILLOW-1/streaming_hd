import numpy as np
import torch
from torch.nn import functional as F

class Detector(torch.nn.Module):
    def __init__(self,d):
        super().__init__()
        self.step=torch.nn.Linear(d,1)
        self.pair=torch.nn.Linear(3*d,1)

    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        return self.read(e,splits)

    def read(self,e,splits):
        assert sum(splits)==len(e)
        w1,w2,w3=self.pair.weight[0].chunk(3)
        logits=self.step(e).flatten().double()
        q=logits.sigmoid()
        log_clean=F.logsigmoid(-logits.detach())
        ps=[]
        for x,g,lc in zip(e.split(splits),q.detach().split(splits),log_clean.split(splits)):
            # Rows t, columns i. The diagonal contributes g[t] separately.
            l=lc.cumsum(0)
            a=(l[:,None]-l[None,:]).tril(-1).exp().tril(-1)*g[None,:]
            z=(x*w3)@x.T+(x@w1)[None,:]+(x@w2)[:,None]+self.pair.bias
            ps.append(g+(a*z.sigmoid().double()).sum(1))
        return torch.stack((q,torch.cat(ps).clamp(max=1)),1)

def corrected(z,splits):
    return z

def direct_loss(z,y,c,splits):
    return F.binary_cross_entropy(z,torch.stack([y,c],1).to(z),reduction='sum')/len(y)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    return z if model.training else corrected(z,splits)
