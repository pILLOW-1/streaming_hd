import json,time,gzip,os
from pathlib import Path
while not Path('ready').exists():time.sleep(2)
import torch,numpy as np
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel,Qwen3_5TextConfig
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.preprocessing import normalize
torch.set_grad_enabled(False)
cfg=Qwen3_5TextConfig(**json.load(open('config.json'))['text_config'])
cfg._attn_implementation='sdpa'
cfg.num_hidden_layers=48
cfg.layer_types=cfg.layer_types[:48]
with torch.device('cuda'):
 torch.set_default_dtype(torch.bfloat16)
 net=Qwen3_5TextModel(cfg)
 torch.set_default_dtype(torch.float32)
net.norm=torch.nn.Identity()
net.eval()
weights=json.load(open('model.safetensors.index.json'))['weight_map']
params=dict(net.named_parameters())
pref=next(k[:-len('embed_tokens.weight')] for k in weights if k.endswith('embed_tokens.weight') and 'mtp' not in k)
files={}
for k in params:files.setdefault(weights[pref+k],[]).append(k)
for f,keys in files.items():
 with safe_open(f,framework='pt',device='cpu') as h:
  for k in keys:params[k].copy_(h.get_tensor(pref+k))
print('loaded',len(params),torch.cuda.memory_allocated())
from branch import Branch
import torch.nn.functional as F
import sys,subprocess
nl=Tokenizer.from_file('tokenizer.json').encode('\n\n',add_special_tokens=False).ids
assert len(nl)==1
rows=json.load(gzip.open('data.gz'))
dom=rows[0][0];depth=48 if dom=='Logic' else 47
assert all(r[0]==dom and r[1] in ('train','val') for r in rows)
assert len(set(x[2] for x in rows))==len(rows)
net.config.num_hidden_layers=depth
# Numerical gate with synthetic tokens. No repeated evaluation data.
test=[11,222,33,44,55,66,77,88,10,23,34,45,56,67,78,89,90]*6
cuts=[13,48,len(test)]
ref=[net(torch.tensor([test[:j]+nl],device='cuda'),use_cache=False).last_hidden_state[0] for j in cuts]
branch=Branch(net)
x,v=branch.forward(test,cuts,nl[0],depth)
sim=[float(F.cosine_similarity(v[j].float(),h[-1].float(),dim=0)) for j,h in enumerate(ref)]
sim.append(float(F.cosine_similarity(x.float(),ref[-1][:-1].float(),dim=1).mean()))
print('GATE',sim)
assert min(sim)>.98
start=last=time.time();count=0;done=0
Path('cache').mkdir(exist_ok=True)
for i in sorted(range(len(rows)),key=lambda i:-len(rows[i][3])):
 _,split,uid,tok,steps=rows[i]
 path=Path('cache')/f'{i}.pt'
 if path.exists():continue
 hidden,extra=branch.forward(tok,[u[2] for u in steps],nl[0],depth)
 starts=torch.tensor([u[1] for u in steps],device='cuda')
 ends=torch.tensor([u[2] for u in steps],device='cuda')
 widths=ends-starts
 ix=torch.arange(len(tok),device='cuda')
 index=torch.searchsorted(ends,ix,right=True)
 mask=ix>=starts[index]
 weight=((ix-starts[index])/(widths[index]-1).clamp_min(1)*3).exp()*mask
 pool=torch.segment_reduce(hidden.float()*weight[:,None],reduce='sum',lengths=ends.diff(prepend=ends.new_zeros(1)))
 den=torch.segment_reduce(weight,reduce='sum',lengths=ends.diff(prepend=ends.new_zeros(1)))
 pool=pool/den[:,None]
 assert torch.isfinite(pool).all() and torch.isfinite(extra).all()
 torch.save((uid,pool.cpu(),extra.cpu()),str(path)+'.partial')
 os.replace(str(path)+'.partial',path)
 count+=len(tok);done+=1
 if done<=3 or time.time()-last>30:
  last=time.time();print(dom,done,len(rows),count,round(count/(last-start)),round(torch.cuda.max_memory_allocated()/1e9,2))
print('EXTRACTED',dom,len(rows),count,time.time()-start)
if Path('fit.py').stat().st_size>500:
 os.execv(sys.executable,[sys.executable,'-u','fit.py'])
