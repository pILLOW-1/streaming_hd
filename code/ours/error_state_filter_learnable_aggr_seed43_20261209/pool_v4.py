"""Bounded token-pool backward, with the reference MLP, normalization and FP32 GEMMs."""
import torch
from learnable_pool import Detector as Base
from pool_v2 import scores

class FrozenWeightedSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, weights, sizes):
        ids = torch.arange(len(sizes),device=sizes.device).repeat_interleave(sizes,output_size=len(tokens))
        result = weights.new_empty((len(sizes),tokens.shape[1]))
        # Bound forward temporary memory while favouring coalesced full-width loads.
        ncols=max(128,min(tokens.shape[1],(512*2**20//(4*len(tokens))//128)*128))
        for col in range(0,tokens.shape[1],ncols):
            block=tokens[:,col:col+ncols].to(torch.float32,copy=True)
            block.mul_(weights[:,None])
            result[:,col:col+ncols]=torch.segment_reduce(block,'sum',lengths=sizes)
        ctx.save_for_backward(tokens,ids)
        return result

    @staticmethod
    def backward(ctx, grad):
        tokens,ids=ctx.saved_tensors
        dw=grad.new_empty(len(tokens))
        for pos in range(0,len(tokens),1024):
            piece=slice(pos,pos+1024)
            dw[piece]=(grad[ids[piece]]*tokens[piece].float()).sum(1)
        return None,dw,None

class Detector(Base):
    def pool(self,tokens,lengths):
        logits=self.token_scorer(tokens.float()).flatten()
        sizes=torch.tensor(lengths,device=tokens.device)
        peaks=torch.segment_reduce(logits.detach(),'max',lengths=sizes)
        weights=(logits-peaks.repeat_interleave(sizes,output_size=len(tokens))).exp()
        norm=torch.segment_reduce(weights,'sum',lengths=sizes)
        weights=weights/norm.repeat_interleave(sizes,output_size=len(tokens))
        return FrozenWeightedSum.apply(tokens,weights,sizes)
