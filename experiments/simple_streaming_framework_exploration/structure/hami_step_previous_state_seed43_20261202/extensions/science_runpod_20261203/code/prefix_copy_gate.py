import torch,numpy as np,json,time
from science_inputs import ScienceInputs
torch.set_num_threads(1)
x=ScienceInputs.__new__(ScienceInputs);x.prefix=torch.randn(3072,5120).pin_memory()
ids=list(range(100,700))+list(range(1000,1600))+list(range(2000,2600))
expected=x.prefix[torch.tensor(ids)].cuda();actual=x.get_prefix(ids)
torch.testing.assert_close(expected,actual,rtol=0,atol=0)
weight=torch.randn(2,5120,device='cuda',requires_grad=True)
a=expected@weight.T;a.sum().backward();g=weight.grad.clone();weight.grad=None
b=actual@weight.T;b.sum().backward();torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(g,weight.grad,rtol=0,atol=0)
def bench(f):
 torch.cuda.synchronize();start=time.perf_counter()
 for _ in range(5):v=f();torch.cuda.synchronize()
 return (time.perf_counter()-start)/5
old=bench(lambda:x.prefix[torch.tensor(ids)].cuda());new=bench(lambda:x.get_prefix(ids))
print(json.dumps(dict(status='PASS',rows=len(ids),width=5120,values_forward_gradients_bitwise=True,old_seconds=old,new_seconds=new,speedup=old/new)))
