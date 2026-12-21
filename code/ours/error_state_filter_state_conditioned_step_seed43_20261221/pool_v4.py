import numpy as np
import torch
from torch.nn import functional as F

class Detector(torch.nn.Module):
    def __init__(self,d):
        super().__init__()
        self.step=torch.nn.Linear(d,2)
        self.events=torch.nn.Linear(d,2)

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
        z=torch.cat([self.step(e),self.events(e)],dim=1).double().sigmoid()
        return Conditional.apply(z,splits)

class Conditional(torch.autograd.Function):
    # Run the two small scalar recurrences on host to avoid one GPU launch per step.
    @staticmethod
    def forward(ctx,z,splits):
        a=z.detach().cpu().numpy()
        out=np.empty((len(a),2))
        state=np.empty_like(out)
        i=0
        for n in splits:
            p=r=0.
            for _ in range(n):
                state[i]=p,r
                u,v,h,k=a[i]
                q=(1-p)*u+p*v
                b=p*(1-v)
                c=r*(1-u)
                p,r=q+b*(1-h)+c*k,b*h+c*(1-k)
                out[i]=q,p
                i+=1
        ctx.data_=(a,state,splits)
        return torch.from_numpy(out).to(z.device)

    @staticmethod
    def backward(ctx,dy):
        a,state,splits=ctx.data_
        g=dy.cpu().numpy()
        dz=np.empty_like(a)
        i=len(a)
        for n in reversed(splits):
            dp=dr=0.
            for _ in range(n):
                i-=1
                u,v,h,k=a[i]
                p,r=state[i]
                dq,gp=g[i]
                dp+=gp
                dz[i]=dq*(1-p),dq*p,(dr-dp)*p*(1-v),(dp-dr)*r*(1-u)
                dp,dr=dp*(v-u)+(1-v)*((1-h)*dp+h*dr),(1-u)*(k*dp+(1-k)*dr)
        return torch.from_numpy(dz).to(dy.device),None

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
