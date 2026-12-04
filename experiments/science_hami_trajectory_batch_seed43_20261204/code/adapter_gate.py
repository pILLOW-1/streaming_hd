import copy,json,torch,numpy as np,os
from pathlib import Path
from pathlib import Path
import worker as w
if os.environ.get("SCIENCE_GATE_ROOT"):
 w.ROOT=Path(os.environ["SCIENCE_GATE_ROOT"]);(w.ROOT/"reports").mkdir(parents=True,exist_ok=True)
from science_inputs import ScienceInputs
def check(width):
 torch.manual_seed(918);a=w.Heads(width).cuda();b=copy.deepcopy(a)
 bank=torch.randn(22,width).bfloat16();prefix=torch.randn(5,width)
 def inp(host):
  x=ScienceInputs.__new__(ScienceInputs);x.bank=bank.pin_memory() if host else bank.cuda();x.prefix=prefix.pin_memory() if host else prefix.cuda();x.bounds=[(0,3),(3,7),(7,12),(12,18),(18,22)];x.lookup=[0,2,3,4];x.trajectories=[(0,3),(3,2)];x.trajectory_for={i:(s,n) for s,n in x.trajectories for i in range(s,s+n)};return x
 for training in [False,True]:
  a.train(training);b.train(training);a.zero_grad(set_to_none=True);b.zero_grad(set_to_none=True)
  torch.manual_seed(217);p=a.forward_positions(inp(False));torch.manual_seed(217);q=b.forward_positions(inp(True));torch.testing.assert_close(p,q,rtol=0,atol=0)
  p.sum().backward();q.sum().backward()
  for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
  assert not a.last_gate.requires_grad and a.last_gate[0]==0 and a.last_gate[2]==0
 return True
if __name__=='__main__':
 w.gate();check(8);check(5120)
 w.m.save_json(w.ROOT/'reports/ADAPTER_GATE.json',dict(status='PASS',worker_SHA256=w.m.sha(w.HERE/'worker.py'),input_adapter_SHA256=w.m.sha(w.HERE/'science_inputs.py'),CPU_GPU_token_prefix_placement_bitwise=True,forward_all_gradients_BN_training_eval=True,unsupervised_gap_and_trajectory_reset=True,widths=[8,5120],input_adapter_only=True,TEST_model_replayed=False))
