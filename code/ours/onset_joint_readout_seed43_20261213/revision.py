from pathlib import Path
import time,os,json,hashlib,sys
import numpy as np
root=Path.cwd()
cfg=json.loads((root/'config.json').read_bytes())
base=root.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(o,allow_nan=False));t.replace(p)
def pair(x,y):
 y=np.sort(y)
 return np.array([.5*(y.searchsorted(x,'left')+y.searchsorted(x,'right')).sum(),len(x)*len(y)])
def metrics(q,p,y,c,idx):
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 u=c&~y&h;r=~c&h
 total=pair(p[u],p[r]);same=sum(pair(p[i][u[i]],p[i][r[i]]) for i in idx)
 def auc(v):return 100*v[0]/v[1]
 def measure(s,t):return [auc(pair(s[t],s[~t&j])) for j in [np.ones(len(y),bool),~h,h]]
 return measure(q,y)+measure(p,c)+[auc(total-same)]
def jackknife(s,t,m,g):
 # Remove every positive and negative of the omitted trajectory. Add back double-subtracted pairs.
 a=t;b=(~t)&m
 pos=np.sort(s[a]);neg=np.sort(s[b])
 winp=.5*(neg.searchsorted(s[a],'left')+neg.searchsorted(s[a],'right'))
 winn=len(pos)-.5*(pos.searchsorted(s[b],'left')+pos.searchsorted(s[b],'right'))
 assert winp.sum()==winn.sum()
 n=g[-1]+1
 tot=winp.sum()
 removed=np.bincount(g[a],winp,minlength=n)+np.bincount(g[b],winn,minlength=n)
 same=np.array([pair(s[a&(g==i)],s[b&(g==i)])[0] for i in range(n)])
 den=(len(pos)-np.bincount(g[a],minlength=n))*(len(neg)-np.bincount(g[b],minlength=n))
 return 100*tot/len(pos)/len(neg),100*(tot-removed+same)/den
def run(d):
 s=Path('/workspace/streaming_hd/ours')/cfg['prior']/'SPLIT.json'
 assert sha(s)==cfg['split_sha256']
 rows=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='val']
 ids=[r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]
 f=base/cfg['base']/d/'CurrentStepFilterWD1e2'/('layer_%02d'%cfg['layers'][d])/'val.npz'
 assert sha(f)==cfg['pins'][d]['val_prediction_sha256']
 with np.load(f) as z:
  assert np.array_equal(z['position_id'],ids)
  y,c=z['y'].astype(bool),z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  vh=z['rho'].reshape(-1)
 n=[len(r['retained_original_step_ids']) for r in rows]
 g=np.repeat(np.arange(len(n)),n)
 idx=np.split(np.arange(len(q)),np.cumsum(n)[:-1])
 hist=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 def cond(u,v):return np.divide(v-u,1-u,out=np.zeros_like(u),where=u<1).clip(0,1)

 pin=cfg['events'][d]
 file=base/cfg['onset']/d/str(pin['layer'])/'H3'/'val.npz'
 assert sha(file)==pin['valsha']
 with np.load(file) as z:
  assert np.array_equal(z['position_id'],ids)
  h=z['probability'].astype(float)
  assert np.allclose(h[:,0],q) and np.allclose(h.sum(1),1)
 hp=h[:,:2].sum(1)
 assert abs(metrics(q,hp,y,c,idx)[3]-100*pin['auc'])<.001
 with np.load(base/cfg['prior_ridge']/d/'val.npz') as z:
  assert np.array_equal(z['position_id'],ids)
  ridge=z['q'].astype(float)
 def L(a):
  z=a.clip(1e-7,1-1e-7)
  return np.log(z/(1-z))
 def S(x):return 1/(1+np.exp(-x))
 trials={'H3':(q,hp)}
 for kind in ['Floor','Carry']:
  for name,t in [('Half',.5),('Full',1),('Strong',2)]:
   u=S(L(h[:,0])+t*(L(ridge)-L(h[:,0])))
   b=np.maximum(u,hp) if kind=='Floor' else u+(1-u)*cond(h[:,0],hp)
   trials[name+kind]=(u,b)
 trials['FullOdds']=(ridge,np.maximum(ridge,S(.5*(L(hp)+L(trials['FullCarry'][1])))))
 ref=metrics(q,p,y,c,idx)
 result=dict(count=len(y),sha=sha(base/cfg["base"]/d/"CurrentStepFilterWD1e2"/("layer_%02d"%cfg["layers"][d])/"val.npz"),domain=d,control=ref,val={},uncertainty={},test=False)
 masks=[np.ones_like(hist),~hist,hist]
 refjack=[jackknife(p,c,z,g) for z in masks]
 for key,(u,v) in trials.items():
   assert np.isfinite(u+v).all() and (u<=v+1e-7).all()
   met=metrics(u,v,y,c,idx)
   result['val'][key]=met
   ci=[]
   for j,z in enumerate(masks):
    m0,j0=refjack[j];m1,j1=jackknife(v,c,z,g)
    assert abs(m1-met[j+3])<1e-7
    diff=j1-j0
    se=np.sqrt(len(n)-1)*np.std(diff)
    ci.append([m1-m0-1.96*se,m1-m0+1.96*se,float(diff.min()),float(diff.max())])
   result['uncertainty'][key]=ci
 write(root/(d+'.json'),result)
 print('done',d)
run(sys.argv[1])
