"""Step log-mean-exp over windows. E1 exponential retained-token prefix events."""
import numpy as np
import torch
from state_model import StateModel
from state_model import _NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(StateModel):
    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        # Project before averaging. FP64 prefix sums avoid cancellation across steps.
        ends=start+sizes
        t=torch.arange(len(tokens),device=tokens.device)
        x=tokens.float()
        raw=self.step(x).flatten().double()
        cs=F.pad(raw.cumsum(0),(1,0))
        widths=torch.tensor([1,4,16,64],device=tokens.device)
        left=t[:,None]
        right=left+widths
        valid=right<=ends[ids,None]
        z=((cs[right.clamp_max(len(tokens))]-cs[left])/widths).masked_fill(~valid,-torch.inf)
        full=(cs[ends]-cs[start])/sizes
        extra=(sizes[:,None]!=widths).all(1)
        full=full.masked_fill(~extra,-torch.inf)
        reduce=lambda x: torch.segment_reduce(x,'sum',lengths=sizes)
        peak=torch.maximum(torch.segment_reduce(z.detach().amax(1),'max',lengths=sizes),full.detach())
        total=reduce((z-peak[ids,None]).exp().sum(1))+(full-peak).exp()
        count=(sizes[:,None]+1-widths).clamp_min(0).sum(1)+extra.long()
        qlog=(peak+total.log()-count.double().log()).float()[:,None]
        # Sum only retained tokens in this trajectory through the current step.
        local=(.003*(t+1-ends[ids]).float()).exp()[:,None]
        traj=torch.arange(len(splits),device=tokens.device).repeat_interleave(torch.as_tensor(splits,device=tokens.device),output_size=len(lens))
        lag=ends[:,None]-ends[None,:]
        valid=(lag>=0)&(traj[:,None]==traj[None,:])
        transport=(-.003*lag.float()).masked_fill(~valid,-torch.inf).exp()
        c=(transport@reduce(x*local))/(transport@reduce(local))
        return torch.cat([qlog,self.recovery(c),self.reentry(c)],1)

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
