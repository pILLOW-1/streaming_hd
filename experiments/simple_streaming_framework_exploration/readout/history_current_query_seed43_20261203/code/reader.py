"""Current-Step-only evidence, queried by the strictly preceding fixed Prefix."""
import copy, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

@triton.jit
def causal_gate(Q,G0,G1,START,LENGTH,OUT,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B);valid=row<N
    start=tl.load(START+row,valid,0);length=tl.load(LENGTH+row,valid,0);previous=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t;tl.store(OUT+i,previous,mask)
        q=tl.load(Q+i,mask,0);a=tl.load(G0+i,mask,0);b=tl.load(G1+i,mask,0)
        previous=q+(1-q)*(previous*b+(1-previous)*a)

class Inputs:
    def __init__(self,data,blocks,e,prefix):
        self.lookup=[];self.bounds=[];self.trajectories=[];bags=[];cursor=0;offset=0
        for row in data.records:
            raw=blocks[row['sample_id']];n=max(row['retained_original_step_ids'])+1
            self.lookup.extend(cursor+int(s) for s in row['retained_original_step_ids']);self.trajectories.append((cursor,n))
            self.bounds.extend((offset+int(lo),offset+int(hi)) for lo,hi in raw[4][:n]);bags.append(raw[3]);offset+=len(raw[3]);cursor+=n
        raw=np.concatenate(bags);self.bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda()
        self.e=e.cuda();self.prefix=prefix.cuda()
        assert len(e)==len(prefix)==len(self.bounds)==cursor
        self.previous=torch.zeros_like(self.prefix)
        for first,n in self.trajectories:self.previous[first+1:first+n]=self.prefix[first:first+n-1]
        self.trajectory_for={i:(first,n) for first,n in self.trajectories for i in range(first,first+n)}
    def tokens(self,positions):
        lengths=np.asarray([self.bounds[int(i)][1]-self.bounds[int(i)][0] for i in positions],dtype=np.int64)
        assert (lengths>0).all()
        ids=np.concatenate([np.arange(*self.bounds[int(i)],dtype=np.int64) for i in positions])
        device=self.bank.device
        return self.bank[torch.as_tensor(ids,device=device)].float(),torch.as_tensor(np.repeat(np.arange(len(positions)),lengths),device=device)
    def histories(self,positions):
        wanted={}
        for i in positions:
            first,n=self.trajectory_for[int(i)];wanted[first]=max(wanted.get(first,0),int(i)-first+1)
        ids=[];starts=[];lengths=[];mapping={}
        for first,n in sorted(wanted.items()):
            starts.append(len(ids));lengths.append(n)
            for i in range(first,first+n):mapping[i]=len(ids);ids.append(i)
        return ids,starts,lengths,[mapping[int(i)] for i in positions]

class Heads(nn.Module):
    def __init__(self,width=5120,rank=16,base=None):
        super().__init__()
        if base is None:
            from model import OrderedHeads
            base=OrderedHeads(width,'linear')
        self.step=base.step;self.conditional_prefix=base.conditional_prefix
        self.continuation=copy.deepcopy(self.conditional_prefix)
        self.query=nn.Linear(width,rank,bias=False);self.key=nn.Linear(width,rank,bias=False)
        self.residual=nn.Linear(width,1,bias=False);nn.init.zeros_(self.residual.weight)
        self.rank=rank;self.last_r=None
    def evidence(self,x,positions,reference=False):
        device=x.prefix.device;index=torch.as_tensor(positions,device=device,dtype=torch.long)
        query=self.query(x.previous[index]);h,segment=x.tokens(positions)
        score=(self.key(h)*query[segment]).sum(1)/math.sqrt(self.rank)
        value=self.residual(h).flatten();n=len(positions)
        if reference:
            return torch.stack([(score[segment==i].softmax(0)*value[segment==i]).sum() for i in range(n)])
        maximum=torch.full((n,),-torch.inf,device=device).scatter_reduce_(0,segment,score.detach(),reduce='amax',include_self=True)
        mass=(score-maximum[segment]).exp()
        numerator=torch.zeros(n,device=device).scatter_add_(0,segment,mass*value)
        denominator=torch.zeros(n,device=device).scatter_add_(0,segment,mass)
        return numerator/denominator
    def bounded_evidence(self,x,positions):
        result=[];current=[];count=0
        for i in positions:
            n=x.bounds[i][1]-x.bounds[i][0]
            if current and count+n>16384:
                result.append(self.evidence(x,current));current=[];count=0
            current.append(i);count+=n
        if current:result.append(self.evidence(x,current))
        return torch.cat(result)
    @torch.no_grad()
    def rollout(self,x,positions):
        ids,starts,lengths,current=x.histories(positions);device=x.prefix.device
        index=torch.as_tensor(ids,device=device);c=x.prefix[index]
        q=self.step(x.e[index]).flatten().sigmoid();g0=self.conditional_prefix(c).flatten().sigmoid()
        g1=(self.continuation(c).flatten()+self.bounded_evidence(x,ids)).sigmoid();gate=torch.empty_like(q)
        gpu=lambda a:torch.as_tensor(a,device=device,dtype=torch.long)
        causal_gate[(triton.cdiv(len(starts),32),)](q,g0,g1,gpu(starts),gpu(lengths),gate,len(starts),32,enable_fp_fusion=False)
        return gate[gpu(current)].detach()
    def forward_positions(self,x,batch=None):
        indices=range(len(x.lookup)) if batch is None else batch.detach().cpu().tolist()
        positions=[x.lookup[i] for i in indices];device=x.prefix.device
        index=torch.as_tensor(positions,device=device)
        gate=self.rollout(x,positions);c=x.prefix[index];e=x.e[index]
        z=self.step(e).flatten();l0=self.conditional_prefix(c).flatten()
        l1=self.continuation(c).flatten()+self.bounded_evidence(x,positions)
        u=gate.log();v=torch.log1p(-gate)
        lr=torch.logaddexp(u+F.logsigmoid(l1),v+F.logsigmoid(l0))
        ln=torch.logaddexp(u+F.logsigmoid(-l1),v+F.logsigmoid(-l0))
        self.last_r=lr.exp().detach();self.last_gate=gate
        return torch.stack((F.logsigmoid(z),F.logsigmoid(-z)+lr,F.logsigmoid(-z)+ln),1)

def model_gate(OrderedHeads,objective):
    from types import SimpleNamespace
    proof=[]
    for width in [8,5120]:
        torch.manual_seed(42);base=OrderedHeads(width,'linear').cuda()
        torch.manual_seed(42);net=Heads(width).cuda()
        for name,v in base.state_dict().items():assert torch.equal(v,net.state_dict()[name]),name
        raw=torch.randn(38,width).bfloat16().view(torch.int16).cpu().numpy().view(np.uint16)
        data=SimpleNamespace(records=[dict(sample_id='A',retained_original_step_ids=[0,2]),dict(sample_id='B',retained_original_step_ids=[0,1])])
        blocks={'A':(None,None,None,raw[:19],np.asarray([[0,4],[5,10],[11,17]])),'B':(None,None,None,raw[19:],np.asarray([[0,6],[7,15]]))}
        e=torch.randn(5,width);c=torch.randn(5,width);x=Inputs(data,blocks,e,c)
        assert torch.equal(x.previous[0],torch.zeros_like(x.previous[0])) and torch.equal(x.previous[3],torch.zeros_like(x.previous[3]))
        assert torch.equal(x.previous[1:3],x.prefix[:2])
        actual=net.forward_positions(x)
        ix=torch.tensor(x.lookup,device='cuda');expected=base(torch.cat((x.e[ix],x.prefix[ix]),1))
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        # Random nonzero residual makes optimized/reference gradients meaningful.
        with torch.no_grad():net.residual.weight.normal_(0,.02)
        other=copy.deepcopy(net);positions=[4,0,2,1];a=net.evidence(x,positions);b=other.evidence(x,positions,True)
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        a.square().sum().backward();b.square().sum().backward()
        for name,p in net.named_parameters():
            q=dict(other.named_parameters())[name]
            if name.startswith(('query.','key.','residual.')):
                assert p.grad is not None and torch.isfinite(p.grad).all()
                torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=3e-3)
        net.zero_grad();lp=net.forward_positions(x)
        objective(lp,torch.tensor([0,1,0,0],device='cuda'),torch.tensor([0,1,1,0],device='cuda'),'ce').backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert not net.last_gate.requires_grad
        # Future and inter-Step separator tokens cannot enter this evidence path.
        before=net.evidence(x,[0]).detach().clone()
        with torch.no_grad():x.bank[4:19]=50
        assert torch.equal(before,net.evidence(x,[0]))
        # Explicit sequential state, including unsupervised original Step1.
        ids=list(range(5));g=net.rollout(x,ids);expected_gate=torch.empty_like(g)
        with torch.no_grad():
            q=net.step(x.e).flatten().sigmoid();g0=net.conditional_prefix(x.prefix).flatten().sigmoid()
            g1=(net.continuation(x.prefix).flatten()+net.bounded_evidence(x,ids)).sigmoid()
            for start,n in x.trajectories:
                previous=torch.zeros((),device='cuda')
                for i in range(start,start+n):
                    expected_gate[i]=previous;previous=q[i]+(1-q[i])*(previous*g1[i]+(1-previous)*g0[i])
        torch.testing.assert_close(g,expected_gate,atol=1e-7,rtol=1e-6)
        proof.append(dict(width=width,parameters=sum(p.numel() for p in net.parameters()),zero_residual_control_equivalence=True,optimized_reference_forward_and_gradient=True,only_current_step_tokens=True,previous_prefix_excludes_current=True,all_original_steps_and_resets=True,own_detached_gate=True))
    return proof
