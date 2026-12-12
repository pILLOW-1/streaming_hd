import os,sys,json,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np
import torch.nn.functional as F
from pathlib import Path
from worker import init,R,m,Inputs
from pooling import pools
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter,marginal_bce
from sklearn.metrics import roc_auc_score

def gate():
 torch.manual_seed(42)
 a=torch.randn(14,3,dtype=torch.float64,requires_grad=True)
 x=_NativeFilter.apply(a,[4,10])
 y=torch_filter(a,[4,10])
 torch.testing.assert_close(x,y)
 torch.testing.assert_close(*[torch.autograd.grad(t.square().sum(),a)[0] for t in [x,y]])
 print('GATE_PASS',flush=True)
def auc(x,y,h):
    a=np.sort(x[y]);v=x[~y]
    z=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    return [float(k*100) for k in (z.mean(),z[~h[~y]].mean(),z[h[~y]].mean())]

layers={'Math':47,'Science':47,'Logic':48,'Multi-hop':48,'Factuality':47}
def ap(x,y):
    idx=(-x).argsort(kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(x[idx])),len(x)-1]
    hits=y[idx].cumsum()[ends]
    return float((np.diff(np.r_[0,hits])*hits/(ends+1)).sum()/hits[-1])
def batches(lengths,order):
    group=[];n=0
    for i in order:
        group.append(i);n+=lengths[i]
        if n>=256:yield group;group=[];n=0
    if group:yield group
def save(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)
from torch import nn
layers={'Math':47,'Science':47,'Logic':48,'Multi-hop':48,'Factuality':47}
def prepare(d):
    path=R.parent.parent/'error_state_filter_current_step_wd1e2_cetus_math_multihop_seed43_20261209/checkpoints'/d/'CurrentStepFilterWD1e2'
    root=path/('layer_%02d'%layers[d])
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    frozen=json.loads((path/'FROZEN.json').read_text())
    assert frozen['layer']==layers[d] and sha(root/'val.npz')==frozen['val_prediction_sha256']
    assert sha(root/'best.pt')==json.loads((root/'DONE.json').read_text())['checkpoint_sha256']
    base=StateModel(5120)
    data=Inputs(d,layers[d],['train','val'])
    parts=[]
    for part in ['train','val']:
        z=data.data[part];rows=data.rows[part]
        lens=[len(sz) for _,sz in rows]
        keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
        assert len(set(keys))==sum(lens)==len(z.y) and np.array_equal(keys,z.keys)
        h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
        bank=np.memmap(part+'.input',mode='w+',dtype='float32',shape=(len(keys),15363))
        buff=torch.from_numpy(bank)
        pos=0
        for block,sz in rows:
            cuts=np.cumsum([0]+sz).tolist()
            raw=(np.asarray(block,dtype=np.uint32)<<16).view(np.float32)
            pooled=pools(raw,list(zip(cuts[:-1],cuts[1:])),0,('step_exp','prefix_exp'))
            diff=[];spread=[]
            for i,j in zip(cuts[:-1],cuts[1:]):
                f=raw[i:j];k=max(1,len(f)//4)
                diff.append(f[-k:].mean(0)-f[:k].mean(0))
                spread.append(f.std(0))
            import mmap
            buff[pos:pos+len(sz),:15360]=torch.from_numpy(np.concatenate([pooled['step_exp'],diff,spread],1).astype(np.float32))
            pos+=len(sz)
            block._mmap.madvise(mmap.MADV_DONTNEED)
            del f,raw,pooled
            if pos%10000<len(sz):
                bank.flush();bank._mmap.madvise(mmap.MADV_DONTNEED)
        assert pos==len(keys)
        x=buff[:,:15360]
        if part=='train':
            scale=x[:,:5120].std(0).median()
            std,mu=torch.std_mean(x[:,5120:],0)
        for chunk in x.split(2048):
            chunk[:,5120:]=((chunk[:,5120:]-mu)/std.clamp_min(1e-6)).clamp(-4,4)*scale*.5
            assert torch.isfinite(chunk).all()
        labels=torch.as_tensor(np.stack([z.y,z.c,h],1),device=x.device,dtype=x.dtype)
        buff[:,15360:]=labels;bank.flush();parts.append((buff,lens,keys))
        print('READY',d,part,len(keys),flush=True)
    return parts
class Head(nn.Module):
 def __init__(self,k):
    super().__init__();self.k=k
    self.base=StateModel(5120)
    self.extra=nn.Linear(10240 if k==3 else 5120,3,bias=False)
    nn.init.zeros_(self.extra.weight)
 def forward(self,x,lens):
    a=self.base
    old=F.linear(x[:,:5120],torch.cat([v.weight for v in (a.step,a.recovery,a.reentry)]),torch.cat([v.bias for v in (a.step,a.recovery,a.reentry)]))
    extra={1:x[:,5120:10240],2:x[:,10240:15360],3:x[:,5120:15360]}[self.k]
    return _NativeFilter.apply(old+self.extra(extra),lens)[:,:2]
def loss_fn(x,pr,k):return marginal_bce(pr,x[:,-3],x[:,-2])
def train(d):
 init();gate()
 (tr,lens,_),(va,vl,keys)=prepare(d)
 y,c,h=va[:,-3:].cpu().numpy().astype(bool).T
 post=h&~y
 def stats(pr):
    q,p=pr.T
    assert np.isfinite(pr).all() and (p>=q-1.e-6).all() and (p<=1+1e-6).all()
    return dict(step=auc(q,y,h),prefix=auc(p,c,h),actual=100*roc_auc_score(c[post],p[post]))
 result=dict(layer=layers[d],positions=len(y),arms={})
 seq=tr.split(lens)
 for k in [1,2,3]:
    torch.manual_seed(42);rng=np.random.default_rng(42)
    model=Head(k).cpu()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    path=R/(d+'.E'+str(k));ck=Path(str(path)+'.state.pt');dst=Path(str(path)+'.best.pt')
    best=None;ep=0
    if ck.exists():
        st=torch.load(ck,weights_only=False);best=st['best'];ep=st['ep']
        model.load_state_dict(st['model']);opt.load_state_dict(st['opt']);rng.bit_generator.state=st['rng']
        torch.set_rng_state(st['cpu']);pass
    while ep<100 and (best is None or ep-best['epoch']<10):
        ep+=1
        for ids in batches(lens,rng.permutation(len(lens))):
            x=torch.cat([seq[j] for j in ids])
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(x,model(x,[lens[j] for j in ids]),k)
            loss.backward();opt.step()
        with torch.no_grad():
            pred=model(va,vl).cpu().numpy().astype(float)
            met=stats(pred);p=pred[:,1]
            rank=(met['prefix'][0]+met['step'][0],ap(p,c)+ap(pred[:,0],y),float(np.log(np.where(c,p,1-p).clip(1e-10,1)).mean()))
            if best is None or rank>best['rank']:
                best=dict(epoch=ep,rank=rank,**met)
                save(dst,dict(model=model.state_dict(),pred=pred,keys=keys,best=best))
            save(ck,dict(ep=ep,best=best,model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=[]))
            print(d,k,ep,best['epoch'],met['prefix'],flush=True)
    saved=torch.load(dst,map_location='cpu',weights_only=False)
    assert keys==saved['keys'] and saved['best']==best
    q,p=saved['pred'].T
    for i,mask in enumerate([np.ones_like(c),c|~h,c|h]):
        assert abs(100*roc_auc_score(c[mask],p[mask])-best['prefix'][i])<1.e-7
    assert abs(100*roc_auc_score(c[post],p[post])-best['actual'])<1e-7
    for i,mask in enumerate([np.ones_like(y),y|~h,y|h]):assert abs(100*roc_auc_score(y[mask],q[mask])-best['step'][i])<1.e-7
    result['arms']['E'+str(k)]=dict(**best,epochs=ep)
    (R/(d+'.partial.json')).write_text(json.dumps(result,allow_nan=False))
 result['verified']=True
 (R/(d+'.json')).write_text(json.dumps(result,allow_nan=False))
 print('VERIFIED',d,flush=True)
if __name__=='__main__':train(sys.argv[1])
