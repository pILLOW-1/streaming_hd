"""Synthetic device-only numerical checks, without any dataset model evaluation."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
import worker as w
ROOT=Path(__file__).resolve().parent.parent;slot=int(sys.argv[1]);w.ROOT=Path('/tmp/uniform_device_gate_'+str(slot));(w.ROOT/'reports').mkdir(parents=True,exist_ok=True);w.gate()
w.m.setup();net=w.Heads().cuda()
with torch.no_grad():net.continuation.weight.add_(.01)
rng=np.random.default_rng(42);e=rng.normal(0,.2,(11,5120)).astype(np.float32);c=rng.normal(0,.2,(11,5120)).astype(np.float32);starts=[0,3,7];lengths=[3,4,4]
x=(torch.from_numpy(e).cuda(),torch.from_numpy(c).cuda(),torch.arange(11,device='cuda'),torch.tensor(starts,device='cuda'),torch.tensor(lengths,device='cuda'))
with torch.inference_mode():actual=net.forward_positions(x).exp().cpu().numpy();gates=net.gates(x).cpu().numpy()
state={k:v.detach().cpu().numpy().astype(np.float64) for k,v in net.state_dict().items()}
def sigmoid(z):return 1/(1+np.exp(-z))
q=sigmoid(e.astype(np.float64)@state['step.weight'].ravel()+state['step.bias'][0]);g0=sigmoid(c.astype(np.float64)@state['conditional_prefix.weight'].ravel()+state['conditional_prefix.bias'][0]);g1=sigmoid(c.astype(np.float64)@state['continuation.weight'].ravel()+state['continuation.bias'][0]);expected=np.empty((11,3),np.float64);history=np.empty(11,np.float64)
for start,n in zip(starts,lengths):
    previous=0.
    for i in range(start,start+n):
        history[i]=previous;r=previous*g1[i]+(1-previous)*g0[i];expected[i]=[q[i],(1-q[i])*r,(1-q[i])*(1-r)];previous=q[i]+(1-q[i])*r
error=float(np.max(np.abs(actual-expected)));history_error=float(np.max(np.abs(gates-history)));assert error<2e-6 and history_error<2e-6
row=dict(status='PASS',slot=slot,device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),torch=torch.__version__,max_probability_error_vs_independent_CPU_float64=error,max_gate_error_vs_independent_CPU_float64=history_error,tolerance=2e-6,parameters=15363,synthetic_only=True,no_dataset_model_inference=True,worker_SHA256=hashlib.sha256((ROOT/'code/worker.py').read_bytes()).hexdigest(),device_gate_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(ROOT/'reports'/('DEVICE_GATE_'+str(slot)+'.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row))
