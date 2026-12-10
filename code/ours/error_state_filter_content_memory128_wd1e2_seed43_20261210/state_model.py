"""Current-step heads with conditional unresolved and recovered content."""
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F


def reference_scan(z, v, lengths):
    result = []
    for logits, content in zip(z.split(lengths),v.split(lengths)):
        u = content.new_zeros(v.shape[1])
        r = torch.zeros_like(u)
        p = omega = logits.new_zeros(())
        for (sq,sr,se), x in zip(logits,content):
            q = sq.sigmoid()
            rho = (sr + x[:64] @ u[:64]).sigmoid()
            eta = (se + x[64:] @ r[64:]).sigmoid()
            gate = q.detach()
            a,b = (1-gate)*p*(1-rho),(1-gate)*omega*eta
            c,d = (1-gate)*p*rho,(1-gate)*omega*(1-eta)
            p,omega = gate+a+b,c+d
            u,r = ((gate*x+a*u+b*r)/torch.where(p>0,p,1.),
                   (c*u+d*r)/torch.where(omega>0,omega,1.))
            result.append(torch.stack((q,p,rho,eta)))
    return torch.stack(result)


class StateModel(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.step = nn.Linear(width,1)
        self.recovery = nn.Linear(width,1)
        self.reentry = nn.Linear(width,1)
        self.projection = nn.Linear(width,128,bias=False)
        nn.init.normal_(self.projection.weight,std=.02/width**.5)
        self.register_buffer('mu',torch.zeros(width))
        self.register_buffer('sigma',torch.ones(width))

    @torch.no_grad()
    def fit_train_statistics(self,rows):
        total = torch.zeros_like(self.mu,dtype=torch.float64)
        squared = torch.zeros_like(total)
        count = 0
        for row in rows:
            x = row.double()
            total += x.sum(0)
            squared += x.square().sum(0)
            count += len(x)
        mean = total/count
        self.mu.copy_(mean)
        self.sigma.copy_((squared/count-mean.square()).clamp_min(0).sqrt().clamp_min(1e-6))

    def forward_batch_events(self,e,lengths,cached_cosines=None):
        lengths = tuple(map(int,lengths))
        if not lengths or min(lengths)<1 or sum(lengths)!=len(e):
            raise ValueError('Expected complete nonempty trajectories')
        heads=(self.step,self.recovery,self.reentry)
        z=F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))
        v=self.projection((e-self.mu)/self.sigma)
        if e.is_cuda:
            from kernels import MemoryScan
            offsets=torch.tensor([0,*accumulate(lengths)],dtype=torch.int32,device=e.device)
            events=MemoryScan.apply(z.contiguous(),v.contiguous(),offsets)
        else:
            events=reference_scan(z,v,lengths)
        # Bound only the reported probability against round-off at one.
        return torch.stack((events[:,0],events[:,1].clamp(0,1),events[:,2],events[:,3]),dim=1)

    def forward_batch(self,e,lengths):
        return self.forward_batch_events(e,lengths)[:,:2]

    def forward(self,e):
        return self.forward_batch(e,[len(e)])


def marginal_bce(probabilities,y_step,y_prefix):
    targets=torch.stack((y_step,y_prefix),dim=-1).to(probabilities)
    return F.binary_cross_entropy(probabilities,targets,reduction='sum')/len(targets)
