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
query=Tokenizer.from_file('tokenizer.json').encode('\n\nDoes the reasoning so far still rely on any incorrect intermediate conclusion that has not been corrected?',add_special_tokens=False).ids
data=json.load(gzip.open('data.gz'))
def score(rows,features):
 y=np.array([a[2][2] for a in rows])
 tr=np.array([a[0]=='train' for a in rows])
 ids=np.array([a[1] for a in rows])[~tr]
 stats=dict(train=int(tr.sum()),val=int((~tr).sum()),val_pos=int(y[~tr].sum()))
 for i,name in enumerate(['endpoint','query']):
  x=normalize(features[:,i].astype('float64'))
  model=LogisticRegression(C=1,max_iter=1000).fit(x[tr],y[tr])
  z=model.decision_function(x[~tr]);v=y[~tr]
  within=[]
  for j in np.unique(ids):
   mask=ids==j
   if np.unique(v[mask]).size==2:within.append(auc(v[mask],z[mask]))
  stats[name]=dict(auc=auc(v,z),within=float(np.mean(within)),pairs=len(within))
 return stats
for dom,depth in [('Science',47),('Logic',48),('Factuality',47)]:
 net.config.num_hidden_layers=depth
 rows=sorted([(split,i,j,x) for d,split,i,x,u in data if d==dom for j in u],key=lambda a:a[2][1])
 assert len(set((i,j[0]) for _,i,j,_ in rows))==len(rows)
 feats=[];t=time.time();a=0;last=t;nt=0
 while a<len(rows):
  b=a+1
  while b<len(rows) and (b-a+1)*(rows[b][2][1]+len(query))<=10000 and b-a<32:b+=1
  chunk=rows[a:b];seq=[x[:j[1]]+query for _,_,j,x in chunk]
  size=max(map(len,seq))
  inp=torch.tensor([x+[0]*(size-len(x)) for x in seq],device='cuda')
  hidden=net(input_ids=inp,use_cache=False).last_hidden_state
  idx=torch.arange(len(chunk),device='cuda');ends=torch.tensor([len(x)-1 for x in seq],device='cuda')
  f=torch.stack((hidden[idx,ends-len(query)],hidden[idx,ends]),1).float().cpu().numpy()
  assert np.isfinite(f).all()
  feats.append(f);nt+=sum(map(len,seq));a=b
  del hidden
  if time.time()-last>25 or len(feats)==1:
   last=time.time();print(dom,a,len(rows),nt,round(nt/(last-t)),round(last-t))
 res=score(rows,np.concatenate(feats))
 print(dom,res)
 Path(dom+'.json').write_text(json.dumps(res))
print('COMPLETE')

