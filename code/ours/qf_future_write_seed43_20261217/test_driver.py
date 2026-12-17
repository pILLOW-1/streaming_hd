import sys,subprocess,os,torch
from state_model import torch_filter,_NativeFilter
torch.manual_seed(123)
z=torch.randn(15,4,dtype=torch.double,requires_grad=True)
lengths=(5,1,9)
v=torch_filter(z,lengths)
a=_NativeFilter.apply(z,lengths)
torch.testing.assert_close(v,a)
w=torch.randn_like(v)
def grad(x):return torch.autograd.grad(x,z,retain_graph=True)[0]
torch.testing.assert_close(grad((v*w).sum()),grad((a*w).sum()))
for i in range(15):
 g=grad(a[i,1])
 assert g[:,0].abs().max()==0 and g[i:,3].abs().max()==0
assert grad(a[1,1])[0,3]!=0
print('PASS future-only gradients and native equivalence',flush=True)
def launch(*args):
 return subprocess.Popen([sys.executable,'-u',*args],env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
prep=launch('source_cache.py','0')
jobs=[]
for dom,layer in [('Logic','48'),('Factuality','47'),('Science','47')]:
 if dom=='Science':assert prep.wait()==0
 free,total=torch.cuda.mem_get_info()
 print(dom,free,total,flush=True)
 if free<7*1024**3:
  for job in jobs:job.wait()
 jobs.append(launch('evaluate_test.py',dom,layer))
assert [job.wait() for job in jobs]==[0]*3
print('VERIFIED_ALL_TEST',flush=True)
