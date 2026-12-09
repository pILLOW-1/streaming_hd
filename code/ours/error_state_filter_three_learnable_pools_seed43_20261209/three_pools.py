"""One shared scoring trunk, three independent step-local softmaxes."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path
import hashlib
from learnable_pool import Detector as Shared
from pool_v2 import scores as explicit_scores
from pool_v4 import FrozenWeightedSum
from state_model import native_kernel, _NativeFilter, torch_filter

class Detector(Shared):
    def __init__(self,width):
        super().__init__(width)
        previous=self.token_scorer[-1]
        # Avoid shifting the control's subsequent dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            last=nn.Linear(previous.in_features,3)
        with torch.no_grad():
            last.weight.copy_(previous.weight.expand_as(last.weight))
            last.bias.copy_(previous.bias.expand_as(last.bias))
        self.token_scorer[-1]=last

    def pool(self,tokens,lengths):
        logits=self.token_scorer(tokens.float())
        sizes=torch.tensor(lengths,device=tokens.device)
        pools=[]
        for col in logits.unbind(1):
            line=col.contiguous()
            maximum=torch.segment_reduce(line.detach(),'max',lengths=sizes)
            w=(line-maximum.repeat_interleave(sizes,output_size=len(tokens))).exp()
            denom=torch.segment_reduce(w,'sum',lengths=sizes)
            w=w/denom.repeat_interleave(sizes,output_size=len(tokens))
            pools.append(FrozenWeightedSum.apply(tokens,w,sizes))
        return tuple(pools)

    def forward_batch_events(self,pools,lengths,cached_cosines=None):
        if cached_cosines is not None or len(pools)!=3:
            raise ValueError('Expected three current-step pools')
        lengths=tuple(int(x) for x in lengths)
        if not lengths or min(lengths)<1 or any(e.ndim!=2 or len(e)!=sum(lengths) for e in pools):
            raise ValueError('Incomplete retained trajectory inputs')
        logits=torch.cat([head(e) for head,e in zip((self.step,self.recovery,self.reentry),pools)],dim=1)
        if native_kernel() is not None:
            return _NativeFilter.apply(logits,lengths)
        return torch_filter(logits.to('cpu',torch.float64),lengths).to(logits)

    def tokenwise_events(self, tokens, step_sizes, trajectory_sizes):
        """Apply each linear event head inside its own weighted token sum."""
        values = tokens.float()
        a = self.token_scorer(values)
        sizes = torch.as_tensor(step_sizes, device=tokens.device)
        ids = torch.arange(len(sizes), device=tokens.device).repeat_interleave(sizes, output_size=len(tokens))
        peaks = torch.segment_reduce(a.detach(), 'max', lengths=sizes)
        mass = (a - peaks[ids]).exp()
        alpha = mass / torch.segment_reduce(mass, 'sum', lengths=sizes)[ids]
        heads = (self.step, self.recovery, self.reentry)
        w = torch.cat([head.weight for head in heads])
        b = torch.cat([head.bias for head in heads])
        local = F.linear(values, w)
        logits = torch.segment_reduce(alpha * local, 'sum', lengths=sizes) + b
        if native_kernel() is not None:
            return _NativeFilter.apply(logits, trajectory_sizes)
        return torch_filter(logits.to('cpu', torch.float64), trajectory_sizes).to(logits)


gate_file = Path('/tmp') / ('three_pool_contraction_' + hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def scores(model, rows, indices):
    if not gate_file.is_file():
        return explicit_scores(model, rows, indices)
    chosen = [rows[i] for i in indices]
    bits = np.concatenate([row for row, _ in chosen], axis=0)
    tokens = torch.from_numpy(bits.view(np.int16)).to(model.step.weight.device).view(torch.bfloat16)
    return model.tokenwise_events(tokens, [n for _, sizes in chosen for n in sizes],
                                  [len(sizes) for _, sizes in chosen])
