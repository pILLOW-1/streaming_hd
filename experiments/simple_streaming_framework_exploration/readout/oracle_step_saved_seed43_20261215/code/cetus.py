import numpy as np,torch,hashlib,json,sys,os
from pathlib import Path
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def auc(y,s):
 a=np.sort(s[y]);b=s[~y]
 return 100*(1-(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right')).mean()/(2*len(a)))
def run(dom,folder,layer,ck,rows,out,testsha):
 out.mkdir(exist_ok=True,parents=True)
 fp=folder/'test.npz';best=folder/f'layer_{layer:02d}'/'best.pt'
 assert sha(fp)==testsha and sha(best)==ck
 with np.load(fp,allow_pickle=False) as f:
  ids,y,c,q,p=[f[k].reshape(-1) for k in ('position_id','y','c','step','prefix')]
 assert len(ids)==len(set(ids)) and (y<=c).all()
 saved=out/'events.npz'
 if not saved.exists():
  sd=torch.load(best,map_location='cpu',weights_only=True)
  names=['step','recovery','reentry']
  w=torch.cat([sd[k+'.weight'] for k in names]);b=torch.cat([sd[k+'.bias'] for k in names])
  with torch.no_grad():
   data=[]
   for x in rows:
    assert x.device.type=='cpu' or x.device.type=='cuda'
    data.append(torch.sigmoid(torch.nn.functional.linear(x.float(),w.to(x.device),b.to(x.device)).double()).cpu())
   v=torch.cat(data).numpy()
  assert v.shape==(len(ids),3) and np.isfinite(v).all()
  np.savez_compressed(saved,position_id=ids,prob=v,ck=ck)
 with np.load(saved) as z:
  assert np.array_equal(z['position_id'],ids) and z['ck']==ck
  q1,r,e=z['prob'].T
 o=np.zeros(len(y));ref=o.copy();hist=np.zeros(len(y),bool);t0=None;groups=set()
 for i,k in enumerate(ids):
  t,j=k.rsplit(':',1)
  if t!=t0:
   assert t not in groups
   groups.add(t);t0=t;last=-1;h=False;u=v=a=b=0.
  assert int(j)>last;last=int(j)
  hist[i]=h;h=h or bool(c[i])
  u,v=q[i]+(1-q[i])*(u*(1-r[i])+v*e[i]),(1-q[i])*(u*r[i]+v*(1-e[i]))
  a,b=y[i]+(1-y[i])*(a*(1-r[i])+b*e[i]),(1-y[i])*(a*r[i]+b*(1-e[i]))
  o[i]=a;ref[i]=u
 err=[float(np.max(abs(x-z))) for x,z in [(q1,q),(ref,p)]]
 print(dom,err,flush=True)
 assert max(err)<.001
 def metrics(s):return [auc(c[m]==1,s[m]) for m in [np.ones_like(hist),~hist|(c==1),hist|(c==1)]]
 result=dict(domain=dom,layer=layer,n=len(y),trajectories=len(groups),sha=sha(saved),testsha=testsha,checkpoint=ck,error=err,baseline=metrics(p),oracle=metrics(o),reconstructed=metrics(ref),step=auc(y==1,q))
 assert max(abs(x-z)for x,z in zip(result['baseline'],result['reconstructed']))<.02
 (out/'result.json').write_text(json.dumps(result))
 print(json.dumps(result),flush=True)
PINS={'Math':'e96b0869f62f9f8a18bd01f78a888bd19a07786e8a30d6403fdf5926d64e8785','Multi-hop':'e8445711e0297321eabcbd6a4dd587831a9560d14236608549ce29111270392b'}
P=Path('/shared/homes/u26487468/agent_uncertainty_quantification')
name='error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209'
D=P/'experiments/streaming_hd/runs';R=D/name;C=P/'workspaces/streaming_hd/ours'/name/'code'
cfg=read(C/'config.json');assert sha(C/'SPLIT.json')==cfg['split_sha256']
for dom in ['Math','Multi-hop']:
 f=R/'checkpoints'/dom/'CurrentStepFilterWD1e2'
 fr=read(f/'FROZEN.json');layer=fr['layer']
 folder=R/'test_sources'/dom/f'layer_{layer:02d}'
 ready=read(folder/'READY.json')
 bind=read(Path(cfg['source_bindings']))[dom][str(layer)]
 assert sha(Path(bind['source_index']))==bind['source_index_SHA256']
 source=read(Path(bind['source_index']))['rows']
 assert sha(folder/'e.raw')==ready['SHA256']['e']
 raw=np.memmap(folder/'e.raw',mode='r',dtype=np.float32,shape=(ready['positions'],5120))
 off=0;ids=[];rows=[]
 for rec in read(C/'SPLIT.json')['domains'][dom]['records']:
  if rec['split']!='test':continue
  sid=rec['sample_id'];src=source[sid];ii=rec['retained_original_step_ids']
  assert ii==src['retained_original_step_ids'] and ii==sorted(set(ii))
  rows.append(torch.from_numpy(raw[off+np.array(ii)]));off+=src['all_original_steps']
  ids.extend(sid+':'+str(i) for i in ii)
 assert off==len(raw) and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==ready['position_digest']
 assert np.array_equal(np.load(f/'test.npz')['position_id'],ids)
 run(dom,f,layer,fr['checkpoint_sha256'],rows,D/'oracle_step_saved_seed43_20261215'/dom,PINS[dom])
 del raw,rows
