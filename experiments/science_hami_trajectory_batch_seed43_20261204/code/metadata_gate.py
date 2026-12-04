import torch,numpy as np,json
from science_inputs import ScienceInputs
from reader_host import Inputs
x=ScienceInputs.__new__(ScienceInputs);x.trajectories=[(0,109),(109,71),(180,190)];x.trajectory_for={i:(s,n) for s,n in x.trajectories for i in range(s,s+n)}
lens=np.random.default_rng(31).integers(1,200,len(x.trajectory_for));bounds=np.cumsum(np.r_[0,lens]);x.bounds=list(zip(bounds[:-1],bounds[1:]));x.bank=torch.arange(int(bounds[-1])*8,dtype=torch.float32).reshape(-1,8).bfloat16().cuda()
cases=[list(range(370)),[1,1,9,3,108,181,208,181],[12,231,78,183]]
for _ in range(30):cases.append(np.random.default_rng(_).integers(0,370,256).tolist())
for pos in cases:
 assert x.histories(pos)==Inputs.histories(x,pos)
 got,ls=x.tokens(pos);ids=np.concatenate([np.arange(*x.bounds[i]) for i in pos]);ref=x.bank[torch.as_tensor(ids,device='cuda')].float();torch.testing.assert_close(got,ref,rtol=0,atol=0);assert ls==[int(lens[i]) for i in pos]
print(json.dumps(dict(status='PASS',cases=len(cases),history_ID_start_length_mapping_exact=True,coalesced_tokens_bitwise=True,duplicates_and_arbitrary_order=True)))
