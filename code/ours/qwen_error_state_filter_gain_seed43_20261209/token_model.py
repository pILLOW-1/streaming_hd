"""Compare a retained step's token evidence with several causal candidate error sources."""
import heapq

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from state_model import StateModel as ParentModel
from state_model import _NativeFilter, native_kernel, torch_filter


def past_sources(proposal, lengths):
    """Previous retained step and three distinct high-proposal older steps."""
    values=proposal.detach().flatten().cpu().tolist()
    indices=np.full((len(values),4),-1,dtype=np.int64)
    start=0
    for length in lengths:
        best=[]
        for i in range(start,start+length):
            if i>start:
                older=[j for _,j in sorted(best,reverse=True) if j!=i-1][:3]
                indices[i,:1+len(older)]=[i-1,*older]
            heapq.heappush(best,(values[i],i))
            if len(best)>4:
                heapq.heappop(best)
        start+=length
    return torch.as_tensor(indices,device=proposal.device)


class TokenRelations(nn.Module):
    def __init__(self, outputs, channels=19, rank=12):
        super().__init__()
        self.rank=rank
        self.embed=nn.Linear(channels,rank)
        self.pair=nn.Linear(4*rank+1,rank)
        self.read=nn.Linear(4*rank,outputs,bias=False)
        nn.init.zeros_(self.read.weight)

    def forward(self,tokens,mask,indices,prior):
        src=indices.clamp_min(0)
        valid_src=indices>=0
        current=self.embed(tokens).tanh()
        hist=current[src]
        current_direction=F.normalize(current,dim=-1)
        historical_direction=F.normalize(hist,dim=-1)
        # Each historical step gets its own token alignment with an explicit null.
        similarities=torch.einsum("trd,tkud->tkru",current_direction,historical_direction)*4.
        old_mask=mask[src]&valid_src.unsqueeze(-1)
        similarities=similarities.masked_fill(~old_mask.unsqueeze(2),-torch.inf)
        padded=F.pad(similarities,(0,1),value=0.)
        weights=padded.softmax(-1)[...,:-1]
        matched=torch.einsum("tkru,tkud->tkrd",weights,hist)
        query=current[:,None,:,:].expand_as(matched)
        pair_input=torch.cat((query,matched,query-matched,query*matched,weights.sum(-1,keepdim=True)),dim=-1)
        pair=self.pair(pair_input).tanh()
        denom=mask.sum(1,keepdim=True).clamp_min(1)
        per_source=(pair*mask[:,None,:,None]).sum(2)/denom.unsqueeze(-1)
        per_source=per_source*prior[src].unsqueeze(-1)*valid_src.unsqueeze(-1)
        # Multiple earlier sources can contribute to the same readout.
        avg_relation=per_source.sum(1)/valid_src.sum(1,keepdim=True).clamp_min(1)
        maximum=per_source.masked_fill(~valid_src.unsqueeze(-1),-torch.inf).amax(1)
        maximum=torch.where(valid_src.any(1,keepdim=True),maximum,torch.zeros_like(maximum))
        local_mean=(current*mask.unsqueeze(-1)).sum(1)/denom
        local_max=current.masked_fill(~mask.unsqueeze(-1),-torch.inf).amax(1)
        return self.read(torch.cat((local_mean,local_max,avg_relation,maximum),dim=-1))


class StateModel(ParentModel):
    def __init__(self,width=5120):
        super().__init__(width)
        self.width=width
        self.register_buffer("proposal_weight",torch.zeros(1,width))
        self.register_buffer("proposal_bias",torch.zeros(1))
        self.endpoint=nn.Linear(width,1,bias=False)
        nn.init.zeros_(self.endpoint.weight)
        self.step_tokens=TokenRelations(1)
        self.prefix_tokens=TokenRelations(2)

    def load_parent(self,state):
        for name in ("step","recovery","reentry"):
            getattr(self,name).load_state_dict({k:state[f"{name}.{k}"] for k in ("weight","bias")})
        with torch.no_grad():
            self.proposal_weight.copy_(self.step.weight)
            self.proposal_bias.copy_(self.step.bias)

    def forward_batch_events(self,packed,lengths,cached_cosines=None):
        lengths=tuple(int(i) for i in lengths)
        width=self.width
        if (cached_cosines is not None or packed.ndim!=2 or packed.shape[1]!=2*width+160
                or not lengths or min(lengths)<1 or sum(lengths)!=len(packed)):
            raise ValueError("Invalid packed retained-token trajectories")
        e,endpoint,compact,valid=packed.detach().split((width,width,152,8),dim=1)
        mask=valid.bool()
        if not mask.any(1).all():
            raise ValueError("Expected a valid token in each retained step")
        features=compact.reshape(-1,8,19)
        # A fixed soft saturation preserves the sign and limits the scale of the projections.
        tokens=(features/4).tanh()
        proposal=F.linear(e,self.proposal_weight,self.proposal_bias).sigmoid().detach().flatten()
        indices=past_sources(proposal,lengths)
        weights=torch.cat((self.step.weight,self.recovery.weight,self.reentry.weight))
        biases=torch.cat((self.step.bias,self.recovery.bias,self.reentry.bias))
        z=F.linear(e,weights,biases)
        dz_step=self.endpoint(endpoint-e)+self.step_tokens(tokens,mask,indices,proposal)
        dz_events=self.prefix_tokens(tokens,mask,indices,proposal)
        logits=z+torch.cat((dz_step,dz_events),dim=1)
        if native_kernel() is not None:
            return _NativeFilter.apply(logits,lengths)
        return torch_filter(logits.to("cpu",torch.float64),lengths).to(logits)
