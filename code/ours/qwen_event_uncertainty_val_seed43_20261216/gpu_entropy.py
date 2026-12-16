from pathlib import Path as P
import json,os
p=P('/workspace/qwen_relation');w=p/'results/qwen_random622_streaming_a2_20261120/code';idx=p/'indexes/qwen_c18_frozen_history_20261114'
import hashlib,numpy as np,torch
f=open('/tmp/head.safetensors','rb')
assert hashlib.file_digest(f,'sha256').hexdigest()=='1d3479509e21494658f9b64d317f5ea8e55c4025d28c702d6c4d0b356ce8ea06'
f.seek(0);n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))['lm_head.weight']
W=torch.from_numpy(np.memmap(f,mode='c',dtype='uint16',offset=8+n+h['data_offsets'][0],shape=tuple(h['shape']))).view(torch.bfloat16).cuda().float()
run=p/'results/qwen_event_uncertainty_val_seed43_20261216'
for d in ['Logic','Factuality']:
 out=run/'features'/d;out.mkdir(exist_ok=True,parents=True);count=0
 for part in ['val','train','test']:
  a=p/d/part;rec=json.load(open(a/'TOKEN_WRITE_RECEIPT.json'))
  assert rec['model_revision']=='1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'
  if 'offsets_SHA256' in rec:assert hashlib.sha256((a/'TOKEN_OFFSETS.json').read_bytes()).hexdigest()==rec['offsets_SHA256']
  else:
   assert d=='Factuality'
   offset=0
   for row in json.load(open(a/'TOKEN_OFFSETS.json')):
    assert row['offset']==offset
    offset+=row['reasoning_tokens']+row['answer_tokens']
   assert offset==rec['tokens']
  offsets={r['sample_id']:r for r in json.load(open(a/'TOKEN_OFFSETS.json'))}
  index={r['sample_id']:r for r in json.load(open(idx/f'{d}.{part}.json'))['rows']}
  path='layer_64/reasoning_answer.bf16.npy'
  assert (a/path).stat().st_size==rec['files'][path]['bytes']
  mat=np.load(a/path,mmap_mode='r')
  for x in json.load(open(w/'SPLIT.json'))['domains'][d]['records']:
   if x['split']!='val' or x['old_split']!=part:continue
   sid=x['sample_id'];r=offsets[sid];i=index[sid];ids=x['retained_original_step_ids']
   assert i['token_sha']==r['token_SHA256'] and i['origin']==r['spans'][0][0] and ids==sorted(set(ids))
   spans=np.array(i['step_token_spans'])[ids]-i['origin']
   assert len(spans)==len(x['step_hallucination'])==len(x['prefix_hallucination'])
   dest=out/(sid+'.npz');count+=1
   if dest.exists():continue
   pos=np.concatenate([np.arange(max(l,1),u) for l,u in spans])
   assert np.all(np.diff(pos)>0) and pos.max()<r['reasoning_tokens'] and spans.min()>=0
   values=np.full((r['reasoning_tokens'],1),np.nan,np.float32)
   for k in range(0,len(pos),512):
    j=pos[k:k+512];X=torch.from_numpy(mat[r['offset']+j-1]).view(torch.bfloat16).cuda().float()
    L=torch.log_softmax(X@W.T,-1);values[j,0]=-(L.exp()*L).sum(-1).cpu().numpy()
   assert np.isfinite(values[pos]).all()
   with dest.with_suffix('.tmp').open('wb') as t:np.savez(t,original=ids,span=spans,values=values,y=x['step_hallucination'],c=x['prefix_hallucination'])
   dest.with_suffix('.tmp').replace(dest)
  print(d,part,count,flush=True)
 assert count==len(list(out.glob('*.npz')))

