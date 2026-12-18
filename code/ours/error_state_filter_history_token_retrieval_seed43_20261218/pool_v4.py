"""Full causal token retrieval. Project before summing by linearity."""
import torch,numpy as np
from torch import nn
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter

class Detector(StateModel):
    def __init__(self,width):
        super().__init__(width)
        self.Q=nn.Linear(width,32,bias=False)
        self.K=nn.Linear(width,32,bias=False)

    def logits(self,tokens,lens,splits):
        device=tokens.device
        sizes=torch.as_tensor(lens,device=device,dtype=torch.long)
        ids=torch.arange(len(lens),device=device).repeat_interleave(sizes,output_size=len(tokens))
        ends=sizes.cumsum(0)
        ix=torch.arange(len(tokens),device=device)
        pos=(ix-(ends-sizes)[ids]).float()/(sizes[ids]-1).clamp_min(1)
        w=(3*pos).exp()[:,None]
        heads=(self.step,self.recovery,self.reentry)
        W=torch.cat([h.weight for h in heads]+[self.Q.weight,self.K.weight])
        raw=torch.nn.functional.linear(tokens.float(),W)
        reduce=lambda x:torch.segment_reduce(x,'sum',lengths=sizes)
        pooled=reduce(torch.cat((raw[:,:1],raw[:,3:35]),1)*w)/reduce(w)
        q=pooled[:,1:].reshape(-1,2,16).transpose(0,1)
        k=raw[:,35:].reshape(-1,2,16).permute(1,2,0)
        v=raw[:,1:3].T.unsqueeze(-1)
        offsets=np.r_[0,np.cumsum(lens)]
        starts=np.repeat(offsets[np.r_[0,np.cumsum(splits)[:-1]]],splits)
        left=torch.as_tensor(starts,device=device)
        results=[]
        lo=0
        while lo<len(lens):
            start=int(starts[lo])
            hi=min(len(lens),lo+512)
            while (hi-lo)*(offsets[hi]-start)>4000000 and hi>lo+1:
                hi=(lo+hi)//2
            stop=int(offsets[hi])
            cols=ix[None,start:stop]
            mask=(cols<left[lo:hi,None]) | (cols>=ends[lo:hi,None])
            score=torch.bmm(q[:,lo:hi],k[:,:,start:stop])*.25
            att=score.masked_fill_(mask,float('-inf')).softmax(-1)
            results.append(torch.bmm(att,v[:,start:stop]).squeeze(-1).T)
            lo=hi
        return torch.cat([pooled[:,:1],torch.cat(results)],1)+torch.cat([h.bias for h in heads])

def scores(model,rows,indices):
    chosen=[rows[i] for i in indices]
    lengths=[n for _,sizes in chosen for n in sizes]
    splits=tuple(len(sizes) for _,sizes in chosen)
    bits=np.concatenate([row[0] for row in chosen],axis=0)
    tokens=torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    z=model.logits(tokens,lengths,splits)
    if native_kernel() is not None:return _NativeFilter.apply(z,splits)
    return torch_filter(z.to('cpu',torch.float64),splits).to(z)
