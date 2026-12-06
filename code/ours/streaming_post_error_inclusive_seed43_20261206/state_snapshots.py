"""Persist stable optimizer-step boundaries without changing the native update."""
import inspect,os,time,random,json
from pathlib import Path
import numpy as np
import torch
TARGET=None
class BudgetBoundary(Exception):pass
def install(out,deadline):
 global TARGET
 TARGET=(Path(out),float(deadline))
 from torch.optim.optimizer import register_optimizer_step_post_hook
 def hook(optimizer,args,kwargs):
  frame=inspect.currentframe().f_back;native=None
  while frame:
   if frame.f_code.co_name in ['fit_step','fit_prefix'] and frame.f_code.co_filename.endswith('/streaming_original/run.py'):
    native=frame;break
   frame=frame.f_back
  if native is None:return
  v=native.f_locals;model=v.get('model')
  if model is None:return
  # The hook runs after the optimizer has persisted its complete state.
  state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),native_function=native.f_code.co_name,layer=v.get('layer'),epoch=v.get('epoch'),trajectory_order=v.get('order'),next_batch_begin=(v['begin']+64 if 'begin'in v else None),candidates=v.get('candidates',[]),stage='STEP_LBFGS_COMPLETE'if native.f_code.co_name=='fit_step'else'PREFIX_LBFGS_COMPLETE'if isinstance(optimizer,torch.optim.LBFGS)else'PREFIX_ADAMW_BATCH_COMPLETE',time=time.time())
  p=TARGET[0]/'full_state.pt';q=p.with_suffix('.pending');torch.save(state,q);q.replace(p)
  if time.time()>TARGET[1]-70:raise BudgetBoundary('Full optimizer/RNG state retained at native update boundary')
 return register_optimizer_step_post_hook(hook)
