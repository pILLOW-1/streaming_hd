from base import *
from state_model import _NativeFilter,torch_filter
from torch import nn
import torch.nn.functional as F

def reduce(x,n):return torch.segment_reduce(x,'sum',lengths=n)
def pool(rows,ids):
 data=[rows[j] for j in ids];lengths=[len(a[1]) for a in data]
 sizes=[int(n) for _,arr in data for n in arr]
 raw=torch.from_numpy(np.concatenate([x[0] for x in data]).view(np.int16)).view(torch.bfloat16).cuda().float()
 n=torch.tensor(sizes,device='cuda')
 ix=torch.repeat_interleave(torch.arange(len(n),device='cuda'),n,output_size=len(raw))
 pos=3*(torch.arange(len(raw),device='cuda')-(n.cumsum(0)-n)[ix])/(n[ix]-1).clamp_min(1)
 w=pos.exp();w=w/reduce(w,n)[ix]
 e=reduce(raw*w[:,None],n)
 return e

