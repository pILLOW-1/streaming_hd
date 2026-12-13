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
 rows=[r for r in json.loads(s.read_bytes())['domains'][d]['records'] if r['split']=='test']
 ids=[r['sample_id']+':'+str(i) for r in rows for i in r['retained_original_step_ids']]
 n=[len(r['retained_original_step_ids']) for r in rows]
 assert len(set(r['question_family_id'] for r in rows))==len(n)
 g=np.repeat(np.arange(len(n)),n)
 idx=np.split(np.arange(len(g)),np.cumsum(n)[:-1])
 y,c=[np.array([j for r in rows for j in r[key+'_hallucination']],bool) for key in ['step','prefix']]
 history=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 fr=cfg['frozen'][d]
 def read(path,pin,reference):
  assert sha(path)==pin
  with np.load(path) as z:
   assert np.array_equal(z['position_id'],ids) and np.array_equal(z['y'],y) and np.array_equal(z['c'],c)
   q,p=(z['q'],z['p']) if 'q'in z else (z['probability'][:,0],z['probability'][:,:2].sum(1))
  np.testing.assert_allclose(metrics(q,p,y,c,idx),reference)
  return [jackknife(s,t,mask,g) for s,t in [(q,y),(p,c)] for mask in [np.ones(len(y),bool),~history,history]]
 orig=read(base/cfg['base']/d/'CurrentStepFilterWD1e2'/'test.npz',cfg['pins'][d]['test_sha'],fr['base'])
 selected=read(base/cfg['selected']/d/'test.npz',fr['sha'],fr['test']['Selected'])
 ci=[]
 for (o,j),(a,k) in zip(orig,selected):
  se=np.sqrt(len(n)-1)*np.std(k-j)
  ci.append([a-o,a-o-1.96*se,a-o+1.96*se])
 write(root/(d+'.json'),dict(domain=d,ci=ci,n=len(n)))
run(sys.argv[1])
