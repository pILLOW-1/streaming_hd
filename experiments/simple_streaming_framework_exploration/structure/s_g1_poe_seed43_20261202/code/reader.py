"""g1-only PoE; detached alarm/state feedback, full GRU BPTT."""
import torch,triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F
from model import OrderedHeads

@triton.jit
def feedback(Q,G0,L1,START,LENGTH,WI,WH,BI,BH,V,GAMMA,OUT,DB,N,B:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B);valid=row<N;start=tl.load(START+row,valid,0);length=tl.load(LENGTH+row,valid,0)
    h0=tl.full((B,),0.,tl.float32);h1=h0;h2=h0;h3=h0;previous=h0
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t;q=tl.load(Q+i,mask,0);g0=tl.load(G0+i,mask,0);l1=tl.load(L1+i,mask,0)
        tl.store(OUT+i,previous,mask);nh0=h0;nh1=h1;nh2=h2;nh3=h3
        for j in tl.static_range(4):
            ir=q*tl.load(WI+j*2)+previous*tl.load(WI+j*2+1)+tl.load(BI+j)
            hr=h0*tl.load(WH+j*4)+h1*tl.load(WH+j*4+1)+h2*tl.load(WH+j*4+2)+h3*tl.load(WH+j*4+3)+tl.load(BH+j)
            iz=q*tl.load(WI+(j+4)*2)+previous*tl.load(WI+(j+4)*2+1)+tl.load(BI+j+4)
            hz=h0*tl.load(WH+(j+4)*4)+h1*tl.load(WH+(j+4)*4+1)+h2*tl.load(WH+(j+4)*4+2)+h3*tl.load(WH+(j+4)*4+3)+tl.load(BH+j+4)
            inn=q*tl.load(WI+(j+8)*2)+previous*tl.load(WI+(j+8)*2+1)+tl.load(BI+j+8)
            hn=h0*tl.load(WH+(j+8)*4)+h1*tl.load(WH+(j+8)*4+1)+h2*tl.load(WH+(j+8)*4+2)+h3*tl.load(WH+(j+8)*4+3)+tl.load(BH+j+8)
            reset=tl.sigmoid(ir+hr);update=tl.sigmoid(iz+hz);candidate=2*tl.sigmoid(2*(inn+reset*hn))-1
            old=tl.where(j==0,h0,tl.where(j==1,h1,tl.where(j==2,h2,h3)));new=(1-update)*candidate+update*old;new=tl.where(mask,new,old)
            nh0=tl.where(j==0,new,nh0);nh1=tl.where(j==1,new,nh1);nh2=tl.where(j==2,new,nh2);nh3=tl.where(j==3,new,nh3)
        h0=nh0;h1=nh1;h2=nh2;h3=nh3;d=h0*tl.load(V)+h1*tl.load(V+1)+h2*tl.load(V+2)+h3*tl.load(V+3)+tl.load(GAMMA)
        tl.store(DB+i,d,mask);g1=tl.sigmoid(l1+d);r=previous*g1+(1-previous)*g0;previous=tl.where(mask,q+(1-q)*r,previous)

class Sg1Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear');import copy
        self.continuation=copy.deepcopy(self.conditional_prefix);self.history=nn.GRU(2,4,batch_first=True);self.bias_readout=nn.Linear(4,1)
        nn.init.zeros_(self.bias_readout.weight);nn.init.zeros_(self.bias_readout.bias)
    def from_packed(self,x,reference=False):
        e,c,starts,lengths,current,selection=x;z=self.step(e).flatten();l0=self.conditional_prefix(c).flatten();l1=self.continuation(c).flatten();q=z.sigmoid().detach()
        if reference:
            bs=[];gs=[]
            for first,n in zip(starts,lengths):
                h=e.new_zeros((1,1,4));previous=e.new_zeros(());local_b=[];local_g=[]
                for i in range(first,first+n):
                    local_g.append(previous.detach());inp=torch.stack((q[i].detach(),previous.detach())).reshape(1,1,2)
                    encoded,h=self.history(inp,h);d=self.bias_readout(encoded[0,0]).flatten()[0];local_b.append(d)
                    r=previous*l1[i].add(d.detach()).sigmoid()+(1-previous)*l0[i].sigmoid();previous=(q[i]+(1-q[i])*r).detach()
                bs.extend(local_b);gs.extend(local_g)
            bias=torch.stack(bs)[current];gate=torch.stack(gs)[current].detach()
        else:
            gate_all=torch.empty_like(q);bias_all=torch.empty_like(q);gpu=lambda a:torch.tensor(a,device=e.device,dtype=torch.int64)
            with torch.no_grad():
                feedback[(triton.cdiv(len(starts),32),)](q,l0.detach().sigmoid(),l1.detach(),gpu(starts),gpu(lengths),self.history.weight_ih_l0,self.history.weight_hh_l0,self.history.bias_ih_l0,self.history.bias_hh_l0,self.bias_readout.weight,self.bias_readout.bias,gate_all,bias_all,len(starts),32,enable_fp_fusion=False)
            # The feedback inputs are detached. Re-evaluating this tiny GRU on
            # those same inputs supplies exact full-BPTT gradients, not a second
            # detector evaluation or a second scientific VAL/TEST call.
            sequences=[torch.stack((q[first:first+n].detach(),gate_all[first:first+n].detach()),1)for first,n in zip(starts,lengths)]
            padded=nn.utils.rnn.pad_sequence(sequences,batch_first=True);packed=nn.utils.rnn.pack_padded_sequence(padded,torch.tensor(lengths),batch_first=True,enforce_sorted=False)
            encoded,_=self.history(packed);states,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True)
            bias=self.bias_readout(states[selection[:,0],selection[:,1]]).flatten();gate=gate_all[current].detach();self.last_rollout_bias=bias_all[current]
        self.last_gate=gate;self.last_bias_prefix=l1[current].detach()+bias;self.last_bias=bias
        a=l1[current]+bias.detach();b=l0[current];lg=gate.log();ln=torch.log1p(-gate)
        lr=torch.logaddexp(lg+F.logsigmoid(a),ln+F.logsigmoid(b));lc=torch.logaddexp(lg+F.logsigmoid(-a),ln+F.logsigmoid(-b));s=z[current]
        self.last_r=lr.exp().detach();return torch.stack((F.logsigmoid(s),F.logsigmoid(-s)+lr,F.logsigmoid(-s)+lc),1)
    def forward_positions(self,x,batch=None):
        ids=list(range(len(x.lookup)))if batch is None else batch.detach().cpu().tolist();return self.from_packed(x.pack(ids))
