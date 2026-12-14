from pathlib import Path
import sys,os,json,time
D='error_state_filter_current_step_wd1e2_seed43_20261209'
src=Path('/workspace/streaming_hd/ours')/D
sys.path.insert(0,str(src))
os.chdir(src)
from worker import *
import source_cache
out=ROOT.parent/'science_slow05_test_seed43_20261214'
dom=sys.argv[1]
assert dom=='Science'
root=out/dom
root.mkdir(exist_ok=True)
source_cache.ROOT=out
(out/'control').mkdir(exist_ok=True)
wd=ROOT/dom/'CurrentStepFilterWD1e2'
ck=wd/'layer_47/best.pt'
assert m.sha(ck)=='536ca5d4776745eee8eff9826a54df455397411e9a1a98571d1db3efff4c63be'
assert m.sha(wd/'test.npz')=='4f133c43c090bb596169d8086436f324dbeb8895815d70fe68d4d20677dc8f8d'
m.setup()
source_cache.build(0)
inputs=Inputs(dom,47,['test'])
d=inputs.data['test']
with np.load(wd/'test.npz',allow_pickle=False) as f:
    assert np.array_equal(f['position_id'],d.keys) and np.array_equal(f['y'],d.y) and np.array_equal(f['c'],d.c)
    q=f['step'].astype(float)
net=StateModel(5120).cuda()
net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
net.eval()
assert len(q)==32454 and len(set(d.keys))==len(q)
assert list(d.keys)==[r['sample_id']+':'+str(i) for r in d.records for i in r['retained_original_step_ids']]
with (root/'TEST_STARTED.json').open('x') as f:json.dump(dict(rate=.05,sha=m.sha(ck)),f)
with torch.inference_mode():
    parts=[]
    for ids,_ in batches(d.records,list(range(len(d.records)))):
        x=torch.cat([inputs.rows['test'][i] for i in ids])
        z=torch.nn.functional.linear(x,torch.cat([net.recovery.weight,net.reentry.weight]),torch.cat([net.recovery.bias,net.reentry.bias]))
        parts.append(z.double().sigmoid().cpu().numpy())
    rho,eta=np.concatenate(parts).T
pred=[];h=[];i=0
for rec in d.records:
    P=W=0.;seen=False
    for j in rec['retained_original_step_ids']:
        a=.05*rho[i];b=.05*eta[i]
        P,W=q[i]+(1-q[i])*(P*(1-a)+W*b),(1-q[i])*(P*a+W*(1-b))
        pred.append(P);h.append(seen);seen=seen or bool(d.c[i]);i+=1
assert i==len(q)
snap(root/'test.npz',position_id=d.keys,y=d.y,c=d.c,step=q,prefix=np.asarray(pred),rho=rho,eta=eta)
def measure(y,x):
    y=np.asarray(y,bool);s=[]
    for mask in [np.ones(len(y),bool),y|~np.asarray(h),y|np.asarray(h)]:
        pos=x[mask&y];neg=np.sort(x[mask&~y])
        v=roc_auc_score(y[mask],x[mask])
        assert abs(v-(neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/2/len(neg))<1e-10
        s.append(float(v*100))
    assert abs(s[0]-np.average(s[1:],weights=[sum(~y&~np.asarray(h)),sum(~y&np.asarray(h))]))<1e-7
    return s
with np.load(root/'test.npz',allow_pickle=False) as f:
    assert np.array_equal(f['position_id'],d.keys) and np.array_equal(f['y'],d.y) and np.array_equal(f['c'],d.c)
    assert np.array_equal(f['step'],q) and np.all((q<=f['prefix'])&(f['prefix']<=1.00000001))
    report=dict(domain=dom,step=measure(d.y,q),prefix=measure(d.c,f['prefix']),positions=i,trajectories=len(d.records),sha=m.sha(root/'test.npz'),checkpoint=m.sha(ck),source=m.sha(wd/'test.npz'),rate=.05)
write(root/'result.json',report)
print(report)
