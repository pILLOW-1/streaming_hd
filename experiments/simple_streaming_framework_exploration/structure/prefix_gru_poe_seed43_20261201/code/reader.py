"""Prefix PoE bias model restricted to detached causal Step alarm sequences."""
import torch
from torch import nn
from torch.nn import functional as F
from model import OrderedHeads

class PrefixGRUHeads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear');self.history=nn.GRU(1,4,batch_first=True);self.bias_readout=nn.Linear(4,1);nn.init.zeros_(self.bias_readout.weight);nn.init.zeros_(self.bias_readout.bias);self.last_r=None;self.last_bias_prefix=None
    def from_packed(self,x):
        e,prefix,starts,lengths,current,selection=x;all_z=self.step(e).flatten();alarm=all_z.sigmoid().detach();sequences=[alarm[first:first+n,None]for first,n in zip(starts,lengths)];padded=nn.utils.rnn.pad_sequence(sequences,batch_first=True);packed=nn.utils.rnn.pack_padded_sequence(padded,torch.tensor(lengths),batch_first=True,enforce_sorted=False);encoded,_=self.history(packed);states,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True);selected=states[selection[:,0],selection[:,1]];bias=self.bias_readout(selected).flatten();z=all_z[current];u=self.conditional_prefix(prefix).flatten()+bias.detach();self.last_bias_prefix=bias;self.last_r=u.sigmoid().detach();return torch.stack([F.logsigmoid(z),F.logsigmoid(-z)+F.logsigmoid(u),F.logsigmoid(-z)+F.logsigmoid(-u)],1)
    def forward_positions(self,x,batch=None):
        ids=list(range(len(x.lookup)))if batch is None else batch.detach().cpu().tolist();return self.from_packed(x.pack(ids))
