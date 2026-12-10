"""Source-specific correction and reactivation rates with noisy-OR output."""
import os
import torch
from torch import nn
from torch.nn import functional as F
import kernels

class CandidateScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, eta, mass, ends):
        n=mass.numel()
        states=torch.zeros_like(rho)
        kernels.forward[(n,)](rho,eta,mass,ends,states,n,64)
        ctx.save_for_backward(rho,eta,mass,ends,states)
        return states
    @staticmethod
    def backward(ctx, grad):
        rho,eta,mass,ends,states=ctx.saved_tensors
        dr=torch.zeros_like(states)
        de=torch.zeros_like(states)
        n=mass.numel()
        kernels.backward[(n,)](rho,eta,mass,ends,states,grad.contiguous(),dr,de,n,64)
        return dr,de,None,None

class StateModel(nn.Module):
    def __init__(self, dim, arm=None):
        super().__init__()
        self.current=nn.Linear(dim,3)
        self.source=nn.Linear(dim,2,bias=False)
        nn.init.zeros_(self.source.weight)
        use_cosine=(arm or os.environ['CANDIDATE_ARM'])=='SourceCosine'
        self.beta=nn.Parameter(torch.zeros(2)) if use_cosine else None

    def evaluate_batch(self, features, lengths, cosine=None):
        logits=self.current(features)
        source=self.source(features)
        q=logits[:,0].double().sigmoid()
        mass=q.detach().float().contiguous()
        sizes=torch.tensor(lengths,device=features.device)
        ends=torch.repeat_interleave(sizes.cumsum(0),sizes,output_size=len(features)).int()
        rates=[]
        for k in range(2):
            z=source[:,k,None]+logits[None,:,k+1]
            if self.beta is not None:
                z=z+self.beta[k]*cosine
            rates.append(z.sigmoid().contiguous())
        a=CandidateScan.apply(*rates,mass,ends)
        log_survival=torch.log1p(-a.double().clamp(min=0,max=1.-1e-12)).sum(0)-F.softplus(logits[:,0].detach().double())
        prefix=-torch.expm1(log_survival)
        return torch.stack((q,prefix,torch.exp(log_survival),log_survival,logits[:,0].double()),1)

    def forward_batch_events(self, features, lengths):
        cosine=None
        if self.beta is not None:
            normalized=F.normalize(features,dim=-1)
            cosine=normalized@normalized.T
        return self.evaluate_batch(features,lengths,cosine)

def marginal_bce(outputs,y,c):
    bce=F.binary_cross_entropy_with_logits(outputs[:,4],y.to(outputs))
    log0=outputs[:,3]
    log1=torch.log((-torch.expm1(log0)).clamp_min(torch.finfo(log0.dtype).tiny))
    return bce-torch.where(c.bool(),log1,log0).mean()
