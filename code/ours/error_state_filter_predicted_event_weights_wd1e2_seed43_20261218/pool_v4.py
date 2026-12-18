"""Independent logits for training, original filter for inference."""
import numpy as np
import torch
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter
from torch.nn import functional as F

class Detector(StateModel):
    def logits(self,tokens,lens,splits):
        sizes=torch.as_tensor(lens,device=tokens.device,dtype=torch.long)
        ids=torch.arange(len(lens),device=tokens.device).repeat_interleave(sizes,output_size=len(tokens))
        start=sizes.cumsum(0)-sizes
        pos=(torch.arange(len(tokens),device=tokens.device)-start[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        e=reduce(tokens.float()*w)/reduce(w)
        heads=(self.step,self.recovery,self.reentry)
        return F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))

@torch.no_grad()
def event_weights(logits,splits):
    sizes=np.ascontiguousarray(splits,dtype=np.int64)
    assert sizes.ndim==1 and (sizes>0).all() and sizes.sum()==len(logits) and logits.shape[1]==3
    z=logits.detach().to('cpu',torch.float64).contiguous()
    kernel=native_kernel()
    if kernel is not None:
        raw=z.numpy()
        events=np.empty((len(z),4),dtype=np.float64)
        recovered=np.empty(len(z),dtype=np.float64)
        kernel.filter_forward(len(sizes),sizes.ctypes.data,raw.ctypes.data,events.ctypes.data,recovered.ctypes.data)
        q=events[:,0]
        states=np.column_stack([events[:,1],recovered])
    else:
        q,rho,eta=z.sigmoid().numpy().T
        states=np.empty((len(z),2))
        p=w=0.
        for i in range(len(z)):
            if i in np.cumsum(sizes)[:-1]:p=w=0.
            p,w=q[i]+(1-q[i])*(p*(1-rho[i])+w*eta[i]),(1-q[i])*(p*rho[i]+w*(1-eta[i]))
            states[i]=p,w
    prior=np.roll(states,1,axis=0)
    prior[np.r_[0,sizes.cumsum()[:-1]]]=0
    return torch.from_numpy((1-q[:,None])*prior).to(logits)

def direct_loss(z,y,c,splits):
    targets=torch.stack([y,1-c,c],1)
    weights=torch.cat([torch.ones_like(z[:,:1]),event_weights(z,splits)],1)
    return F.binary_cross_entropy_with_logits(z,targets,weight=weights,reduction='sum')/len(y)

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    if model.training:return z
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
