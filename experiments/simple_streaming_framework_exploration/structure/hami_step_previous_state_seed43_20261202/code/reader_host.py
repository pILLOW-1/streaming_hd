import torch, numpy as np, copy, math, triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F

@triton.jit
def causal_gate(Q,G0,G1,START,LENGTH,OUT,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B);valid=row<N
    start=tl.load(START+row,valid,0);length=tl.load(LENGTH+row,valid,0);previous=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t;tl.store(OUT+i,previous,mask)
        q=tl.load(Q+i,mask,0);a=tl.load(G0+i,mask,0);b=tl.load(G1+i,mask,0)
        previous=q+(1-q)*(previous*b+(1-previous)*a)

class Inputs:
    def __init__(self,data,blocks,prefix):
        self.lookup=[];self.bounds=[];self.trajectories=[];bags=[];cursor=0;offset=0
        for row in data.records:
            raw=blocks[row['sample_id']];n=max(row['retained_original_step_ids'])+1
            self.lookup.extend(cursor+int(s)for s in row['retained_original_step_ids']);self.trajectories.append((cursor,n))
            self.bounds.extend((offset+int(lo),offset+int(hi))for lo,hi in raw[4][:n]);bags.append(raw[3]);offset+=len(raw[3]);cursor+=n
        raw=np.concatenate(bags);self.bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).pin_memory();self.prefix=prefix.cuda()
        assert len(self.prefix)==len(self.bounds)==cursor
        self.trajectory_for={i:(first,n)for first,n in self.trajectories for i in range(first,first+n)}
    def tokens(self,positions):
        lengths=[self.bounds[int(i)][1]-self.bounds[int(i)][0]for i in positions]
        ids=np.concatenate([np.arange(*self.bounds[int(i)],dtype=np.int64)for i in positions])
        return self.bank[torch.as_tensor(ids,device=self.bank.device)].to(self.prefix.device).float(),lengths
    def histories(self,positions):
        wanted={}
        for i in positions:
            first,n=self.trajectory_for[int(i)];wanted[first]=max(wanted.get(first,0),int(i)-first+1)
        allids=[];starts=[];lengths=[];mapping={}
        for first,n in sorted(wanted.items()):
            starts.append(len(allids));lengths.append(n)
            for i in range(first,first+n):mapping[i]=len(allids);allids.append(i)
        return allids,starts,lengths,[mapping[int(i)]for i in positions]

class Heads(nn.Module):
    def __init__(self,width=5120):
        super().__init__();self.scorer=nn.Sequential(nn.Linear(width,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,1))
        self.conditional_prefix=nn.Linear(width,1);self.continuation=copy.deepcopy(self.conditional_prefix);self.last_r=None
    def step(self,x,lengths):
        logits=self.scorer(x).flatten();device=logits.device
        lens=torch.tensor(lengths,device=device,dtype=torch.int64);width=max(lengths)
        rows=torch.repeat_interleave(torch.arange(len(lengths),device=device),lens)
        starts=torch.cumsum(lens,0)-lens;cols=torch.arange(len(logits),device=device)-torch.repeat_interleave(starts,lens)
        padded=logits.new_full((len(lengths),width),-torch.inf);padded[rows,cols]=logits
        ordered=torch.sort(padded,dim=1,descending=True,stable=True).values;k=torch.div(lens,10,rounding_mode='floor')+1
        selected=torch.arange(width,device=device)[None,:]<k[:,None];normalizer=k.to(logits.dtype).log()
        a=torch.logsumexp(F.logsigmoid(ordered).masked_fill(~selected,-torch.inf),1)-normalizer
        b=torch.logsumexp(F.logsigmoid(-ordered).masked_fill(~selected,-torch.inf),1)-normalizer
        return a,b
    @torch.no_grad()
    def eval_scores(self,x,positions):
        was=self.training;self.eval();result=[]
        try:
            # Bound temporary token tensors without changing eval BN semantics.
            current=[];count=0
            for i in positions:
                n=x.bounds[i][1]-x.bounds[i][0]
                if current and count+n>8192:
                    tokens,lengths=x.tokens(current);result.append(self.step(tokens,lengths));current=[];count=0
                current.append(i);count+=n
            if current:
                tokens,lengths=x.tokens(current);result.append(self.step(tokens,lengths))
            return torch.cat([v[0]for v in result]),torch.cat([v[1]for v in result])
        finally:self.train(was)
    def logp(self,a,b,prefix,gate):
        l0=self.conditional_prefix(prefix).flatten();l1=self.continuation(prefix).flatten();u=gate.log();v=torch.log1p(-gate)
        lr=torch.logaddexp(u+F.logsigmoid(l1),v+F.logsigmoid(l0));ln=torch.logaddexp(u+F.logsigmoid(-l1),v+F.logsigmoid(-l0));self.last_r=lr.exp().detach()
        return torch.stack((a,b+lr,b+ln),1)
    @torch.no_grad()
    def rollout(self,x,positions):
        ids,starts,lengths,current=x.histories(positions);a,b=self.eval_scores(x,ids);q=a.exp()
        c=x.prefix[torch.as_tensor(ids,device=q.device)];g0=self.conditional_prefix(c).flatten().sigmoid();g1=self.continuation(c).flatten().sigmoid();gate=torch.empty_like(q)
        gpu=lambda v:torch.as_tensor(v,device=q.device,dtype=torch.int64)
        causal_gate[(triton.cdiv(len(starts),32),)](q,g0,g1,gpu(starts),gpu(lengths),gate,len(starts),32,enable_fp_fusion=False)
        current=gpu(current);return gate[current].detach(),a[current],b[current]
    def forward_positions(self,x,batch=None):
        indices=range(len(x.lookup))if batch is None else batch.detach().cpu().tolist();positions=[x.lookup[i]for i in indices]
        gate,a,b=self.rollout(x,positions)
        if self.training:
            tokens,lengths=x.tokens(positions);a,b=self.step(tokens,lengths)
        self.last_gate=gate
        return self.logp(a,b,x.prefix[torch.as_tensor(positions,device=x.prefix.device)],gate)
