"""Matched native A2 recipe with its explicit memory removed, and nothing else."""
import os,sys,json,importlib.util,time,resource,hashlib
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from torch.nn import functional as F
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0,str(BASE))
s=importlib.util.spec_from_file_location('native_a2_worker',BASE/'worker.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/a2_without_error_memory_20261130')
from model import OrderedHeads
class NoMemoryHeads(OrderedHeads):
    def __init__(self,width,arm='A2'):
        assert arm=='A2';super().__init__(width,'linear')
    def forward(self,local,prefix,positions=None,all_steps=None,starts=None):
        return super().forward(torch.cat((local,prefix),dim=1))
m.MemoryHeads=NoMemoryHeads
original_features=m.features
def features(data,layer,device):
    # The deleted memory is the only consumer of unannotated historical e_i.
    e,c,pos,starts=original_features(data,layer,'cpu')
    local=e[pos].to(device);c=c.to(device);ix=torch.arange(len(c),device=device)
    return local,c,ix,ix
m.features=features
atomic=m.atomic_torch
def atomic_profile(path,obj):
    atomic(path,obj)
    if Path(path).name=='resume.pt':
        m.save_json(Path(path).parent/'RESOURCE_PROFILE.json',dict(time=time.time(),epoch=obj['epoch'],gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
m.atomic_torch=atomic_profile
def gate():
    m.setup();torch.manual_seed(42);a=m.a2.MemoryHeads(5120,'A2')
    torch.manual_seed(42);b=NoMemoryHeads(5120)
    for k,v in b.state_dict().items():assert torch.equal(v,a.state_dict()[k])
    e=torch.randn(8,5120);c=torch.randn(8,5120);ix=torch.arange(8);starts=torch.zeros(8,dtype=torch.long)
    x=a(e,c,ix,e,starts);y=b(e,c,ix,e,starts)
    assert torch.equal(x,y),(x-y).abs().max()
    assert not any('memory' in k for k in b.state_dict())
    loss=m.objective(y,torch.tensor([0,1,0,1,0,0,1,0]),torch.tensor([0,1,1,1,0,1,1,0]),'ce');loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in b.parameters())
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS_IDENTICAL_INITIAL_HEADS_ZERO_MEMORY_EQUIVALENCE_AND_GRADIENTS',parameters=sum(p.numel()for p in b.parameters()),source_worker_SHA256=m.sha(BASE/'worker.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))
if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':m.fit(sys.argv[2],'A2',int(sys.argv[3]))
    elif action=='finalize':m.finalize(sys.argv[2],'A2')
    else:raise ValueError(action)
