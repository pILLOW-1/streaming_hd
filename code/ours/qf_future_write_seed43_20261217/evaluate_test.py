from worker import *
from events import Events,block,weighted
import hashlib
cfg=m.rd(HERE/'config.json')
dom=sys.argv[1]
root=ROOT/dom;root.mkdir(exist_ok=True)
job='test'
lock=(root/(job+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
limit=m.rd(ROOT/'BUDGET.json')['deadline']-105
def note(**kw):
 kw.update(t=time.time(),domain=dom,peak=torch.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(root/(job+'.status.json'),kw);print(json.dumps(kw),flush=True)
def validate(data,out,prob):
 with np.load(out,allow_pickle=False) as f:
  assert np.array_equal(f['position_id'],data.keys) and len(set(data.keys))==len(data.keys)
  assert np.array_equal(f['y'],data.y) and np.array_equal(f['c'],data.c)
  arr=f['probability']; assert np.allclose(arr,prob) and np.isfinite(arr).all() and arr.min()>=0 and np.allclose(arr.sum(1),1)
  result={};hist=[]
  for rec in data.records:
   ids=rec['retained_original_step_ids'];assert all(i<j for i,j in zip(ids,ids[1:]))
   hist.extend(np.maximum.accumulate([0]+list(rec['prefix_hallucination'][:-1])))
  assert np.array_equal(data.keys,[r['sample_id']+':'+str(i) for r in data.records for i in r['retained_original_step_ids']])
  h=np.asarray(hist,bool)
  for key,t,v in [('step',data.y,arr[:,0]),('prefix',data.c,arr[:,:2].sum(1))]:
   y=np.array(t,bool);a=y|~h;b=y|h;r=h[~y].mean()
   def auc(idx):return float(roc_auc_score(y[idx],v[idx]))
   overall,pre,post=auc(slice(None)),auc(a),auc(b)
   assert abs(overall-(1-r)*pre-r*post)<1e-10
   # Independent saved-score pair count including ties.
   neg=np.sort(v[~y]);pos=v[y]
   assert abs((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg)-overall)<1e-10
   result[key]=dict(AUROC=overall,A_pre=pre,A_post=post,r=float(r))
  return result
m.setup()
keys=cfg['variants']
def bounds(d):return np.r_[0,np.cumsum([len(r['retained_original_step_ids'])for r in d.records])]
def index(ends,ids):return np.concatenate([np.arange(ends[i],ends[i+1])for i in ids])
def evaluate(d,rows,nets):
 res={k:[]for k in nets};ends=bounds(d)
 with torch.no_grad():
  for ids,_ in batches(d.records,list(range(len(d.records)))):
   b=block(rows,ids);ix=index(ends,ids)
   for k,net in nets.items():res[k].append(net.eval()(b).cpu().numpy())
 return {k:probability_array(np.concatenate(v))for k,v in res.items()}
def rank(v):return v['mean_AUROC'],v['mean_AP'],-v['mean_BCE']
pins={'Logic': {'layer': 48, 'epoch': 5, 'metrics': {'step_AUROC': 0.9420638960545954, 'step_AP': 0.2761367489464471, 'step_BCE': 0.036625040941314836, 'prefix_AUROC': 0.8437979591381168, 'prefix_AP': 0.38527805150604627, 'prefix_BCE': 0.27011693575048895, 'mean_AUROC': 0.8929309275963562, 'mean_AP': 0.3307074002262467, 'mean_BCE': 0.1533709883459019}, 'sha': '078d6fe0b6de9bce1b1be1004496471f715c14b4449730e2aa100477133a2c1b', 'valsha': '534642bf95dcc4bb14feb5c00e696697564f5b8f28c38c97ac5df9e747a792fc', 'trained_epochs': 15}, 'Science': {'layer': 47, 'epoch': 3, 'metrics': {'step_AUROC': 0.8435405409619514, 'step_AP': 0.2089867233882257, 'step_BCE': 0.13843864007925163, 'prefix_AUROC': 0.7431115228956104, 'prefix_AP': 0.729740863298467, 'prefix_BCE': 0.6195144168692092, 'mean_AUROC': 0.7933260319287809, 'mean_AP': 0.4693637933433463, 'mean_BCE': 0.3789765284742304}, 'sha': '5de96843871d45276d5509a5d3cb43f05857b57f54c1bad64552ec2b9e4d5ba7', 'valsha': '72f98d26660651418b7c7d0b3ff1f2408e862e8fabe5873721d0b7b3c99b9b7d', 'trained_epochs': 13}, 'Factuality': {'layer': 47, 'epoch': 8, 'metrics': {'step_AUROC': 0.9010804393332178, 'step_AP': 0.46764362872983245, 'step_BCE': 0.1992328800506952, 'prefix_AUROC': 0.8806235851473062, 'prefix_AP': 0.8475190687701977, 'prefix_BCE': 0.469410350776656, 'mean_AUROC': 0.890852012240262, 'mean_AP': 0.6575813487500151, 'mean_BCE': 0.3343216154136756}, 'sha': '2eca042187572b488cb133d835d2e25edacf43f42732d87d4ba40e7c4b206f25', 'valsha': '24911ca0f37e2e539a2e74bd07b2a9bfd6f95805429323b7b6d857a329663040', 'trained_epochs': 18}}

dep=int(sys.argv[2]);k='FutureWrite'
dst=root/str(dep)/k
z=pins[dom]
assert z==m.rd(root/str(dep)/'frozen.json')[k]
assert z['layer']==dep and m.sha(dst/'best.pt')==z['sha'] and m.sha(dst/'val.npz')==z['valsha']
inp=Inputs(dom,dep,['test']);te=inp.data['test']
assert all(not set(te.group)&set(m.Dataset(dom,p).group) for p in ['train','val'])
out=dst/'test.npz'
if not out.exists():
 net=Events(k).cuda()
 net.load_state_dict(torch.load(dst/'best.pt',weights_only=True))
 assert time.time()<limit
 (dst/'TEST_STARTED').open('x').close()
 pr=evaluate(te,inp.rows['test'],{k:net})[k]
 snap(out,position_id=te.keys,y=te.y,c=te.c,probability=pr)
result=validate(te,out,np.load(out)['probability'])
write(root/'test_result.json',dict(test=result,domain=dom,positions=len(te.y),sha=m.sha(out),checkpoint=z['sha'],replay='waived'))
note(stage='test_verified')
