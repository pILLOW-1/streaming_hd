"""Synthetic long-prefix value/derivative check; no detector or data inference."""
import json,importlib.util,sys,hashlib
from pathlib import Path
import torch
from exponential_pool import ExponentialPools
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('experiment_worker',HERE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.m.setup();horizons={}
for domain in ['Logic','Factuality']:
    ends=[]
    for part in ['train','val','test']:
        old=m.m.old_data(domain,part)
        ends.extend(spans[-1][1]-origin for _,origin,spans,*_ in old.history)
    horizons[domain]=max(ends)
n=max(8191,max(horizons.values())+1);assert n<=32768
tokens=torch.randn(n,5120,device='cuda').bfloat16();bounds=torch.tensor([[0,0,1],[0,3,n],[17,111,n-5]],device='cuda')
rows=[]
for bs,bp in [(3.,.003),(-2.,-.017),(0.,0.)]:
 a=torch.tensor(bs,device='cuda',requires_grad=True);b=torch.tensor(bp,device='cuda',requires_grad=True)
 e,c=ExponentialPools.apply(tokens,bounds,a,b);es=[];cs=[]
 for begin,left,end in bounds.tolist():
    raw=tokens.float();bag=raw[left:end];u=torch.linspace(0,1,len(bag),device='cuda');v=torch.arange(end-begin,device='cuda',dtype=torch.float32)
    es.append(((a*u).softmax(0)[:,None]*bag).sum(0));cs.append(((b*v).softmax(0)[:,None]*raw[begin:end]).sum(0))
 er,cr=torch.stack(es),torch.stack(cs)
 assert torch.allclose(e,er,atol=5e-6,rtol=5e-5)and torch.allclose(c,cr,atol=5e-6,rtol=5e-5)
 ge=torch.randn_like(e);gc=torch.randn_like(c)
 actual=torch.autograd.grad((e*ge).sum()+(c*gc).sum(),(a,b));ref=torch.autograd.grad((er*ge).sum()+(cr*gc).sum(),(a,b))
 assert all(torch.allclose(x,y,atol=.02,rtol=5e-4)for x,y in zip(actual,ref)),(actual,ref)
 rows.append(dict(beta_step=bs,beta_prefix=bp,pool_max_abs_error=max(float((e-er).abs().max().detach()),float((c-cr).abs().max().detach())),coefficient_gradient_abs_error=[float((x-y).abs())for x,y in zip(actual,ref)]))
value=dict(status='PASS_SYNTHETIC_PREFIX_COVERING_ACTUAL_MAXIMUM',actual_max_visible_tokens=horizons,synthetic_tokens=n,width=5120,cases=rows,detector_or_backbone_inference=False,pooling_kernel_SHA256=hashlib.sha256((HERE/'exponential_pool.py').read_bytes()).hexdigest())
(ROOT/'reports/LONG_PREFIX_GATE.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
