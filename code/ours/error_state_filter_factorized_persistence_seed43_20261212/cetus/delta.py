import os,sys,json,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np
import torch.nn.functional as F
from pathlib import Path
from worker import init,R,m,Inputs
from pooling import pools
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter,marginal_bce
from sklearn.metrics import roc_auc_score

import state_model as sm
import ctypes
sm._SOURCE+=r"""
extern "C" void walk(int n,const int64_t* lens,const double* x,double* s,const double* ds,double* dx){
 int off=0;
 for(int j=0;j<n;j++){
  int end=off+lens[j];
  if(!dx){
   double p=0,w=0;
   for(int i=off;i<end;i++){
    const double *a=x+5*i;
    double z=(p*(1-a[2])+w*a[3])/(p+w+1e-8);
    z=fmax(1e-6,fmin(1-1e-6,z));
    s[i]=sigmoid(log(z)-log1p(-z)+a[4]);
    p=a[0]+(1-a[0])*a[1]*s[i];w=(1-a[0])*a[1]*(1-s[i]);
   }
  }else{
   double gp=0,gw=0;
   for(int i=end-1;i>=off;i--){
    const double *a=x+5*i;double *b=dx+5*i;
    double f=(ds[i]+(gp-gw)*(1-a[0])*a[1])*s[i]*(1-s[i]);
    b[0]=0;b[1]=(1-a[0])*(gp*s[i]+gw*(1-s[i]));b[4]=f;
    double p=0,w=0;
    if(i>off){auto u=a-5;p=u[0]+(1-u[0])*u[1]*s[i-1];w=(1-u[0])*u[1]*(1-s[i-1]);}
    double den=p+w+1e-8,z=(p*(1-a[2])+w*a[3])/den;
    double g=(z>1e-6&&z<1-1e-6)?f/(z*(1-z)*den):0;
    b[2]=-g*p;b[3]=g*w;gp=g*(1-a[2]-z);gw=g*(a[3]-z);
   }
  }
  off=end;
 }
}
"""
def ptr(x):return x.ctypes.data if x is not None else None
def walk(*args):
 f=sm.native_kernel().walk
 f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5;f.restype=None
 f(len(args[0]),*map(ptr,args))
class Scan(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,lens):
    a=x.detach().cpu().double().contiguous().numpy()
    b=np.array(lens,dtype=np.int64)
    assert sum(lens)==len(x) and a.shape==(len(x),5)
    s=np.empty(len(x))
    walk(b,a,s,None,None)
    ctx.data0=b,a,s
    return torch.from_numpy(s).to(x)
 @staticmethod
 def backward(ctx,dy):
    b,a,s=ctx.data0
    g=np.empty_like(a)
    walk(b,a,s,dy.detach().cpu().double().contiguous().numpy(),g)
    return torch.from_numpy(g).to(dy),None
def gate():
 x=torch.randn(12,5,dtype=torch.double)
 x[:,:4]=x[:,:4].sigmoid();x.requires_grad_()
 y=Scan.apply(x,[5,1,6])
 out=[]
 for group in x.split([5,1,6]):
    p=w=x.new_zeros(())
    for q,a,r,e,b in group:
        v=((p*(1-r)+w*e)/(p+w+1e-8)).clamp(1e-6,1-1e-6)
        h=(v.logit()+b).sigmoid()
        out.append(h)
        p=q.detach()+(1-q.detach())*a*h;w=(1-q.detach())*a*(1-h)
 z=torch.stack(out)
 torch.testing.assert_close(y,z)
 torch.testing.assert_close(*[torch.autograd.grad(t.square().sum(),x)[0] for t in (y,z)])
 print('SCAN_AND_GRAD_PASS',flush=True)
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
    base.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True))
    W=torch.cat([x.weight for x in (base.step,base.recovery,base.reentry)]).detach().numpy().T.copy()
    bias=torch.cat([x.bias for x in (base.step,base.recovery,base.reentry)]).detach().numpy()
    data=Inputs(d,layers[d],['train','val'])
    parts=[]
    for part in ['train','val']:
        z=data.data[part];rows=data.rows[part]
        lens=[len(sz) for _,sz in rows]
        keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
        assert len(set(keys))==sum(lens)==len(z.y) and np.array_equal(keys,z.keys)
        h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
        bank=np.memmap(part+'.input',mode='w+',dtype='float32',shape=(len(keys),10276))
        buff=torch.from_numpy(bank)
        pos=0
        for block,sz in rows:
            cuts=np.cumsum([0]+sz).tolist()
            raw=(np.asarray(block,dtype=np.uint32)<<16).view(np.float32)
            pooled=pools(raw,list(zip(cuts[:-1],cuts[1:])),0,('step_exp','prefix_exp'))
            v=raw@W+bias
            stats=[]
            for i,j in zip(cuts[:-1],cuts[1:]):
                f=v[i:j];k=max(1,len(f)//4);diff=np.diff(f,axis=0,prepend=f[:1])
                stats.append(np.concatenate([f[0],f[-1],f.mean(0),f.std(0),f.min(0),f.max(0),f[-k:].mean(0)-f[:k].mean(0),diff.min(0),diff.max(0),abs(diff).mean(0)]))
            buff[pos:pos+len(sz),:10270]=torch.from_numpy(np.concatenate([pooled['step_exp'],pooled['prefix_exp'],stats],1).astype(np.float32))
            assert torch.isfinite(buff[pos:pos+len(sz),:10270]).all()
            pos+=len(sz)
            import mmap
            block._mmap.madvise(mmap.MADV_DONTNEED)
            del raw,pooled
            if pos%10000<len(sz):
                bank.flush()
                bank._mmap.madvise(mmap.MADV_DONTNEED)
        assert pos==len(keys)
        x=buff[:,:10270]
        if part=='train':
            std,mu=torch.std_mean(x[:,10240:],0)
            q=torch.cat([base.step(block[:,:5120]).detach().flatten().sigmoid() for block in x.split(1024)])
        else:
            with np.load(root/'val.npz',allow_pickle=False) as a:
                for k,v in [('position_id',keys),('y',z.y),('c',z.c)]:assert np.array_equal(a[k],v)
                q=torch.tensor(a['probability'][:,0],device=x.device,dtype=x.dtype)
        x[:,10240:]=(x[:,10240:]-mu)/std.clamp_min(1e-6)
        first=torch.zeros(len(q),device=x.device,dtype=torch.bool)
        first[np.cumsum([0]+lens[:-1])]=True
        a=torch.cat([1-torch.cumprod(1-F.pad(t[:-1],(1,0)),0) for t in q.split(lens)])
        labels=torch.as_tensor(np.stack([z.y,z.c,h],1),device=x.device,dtype=x.dtype)
        buff[:,10270:]=torch.cat([q[:,None],first[:,None],a[:,None],labels],1)
        bank.flush()
        parts.append((buff,lens,keys))
        print('READY',d,part,len(keys),flush=True)
    return parts
class Head(nn.Module):
 def __init__(self,k):
    super().__init__();self.k=k
    self.main=nn.Linear(5120,1 if k<3 else 2)
    if k>1:self.hist=nn.Linear(5120,1)
    if k==3:
        self.obs=nn.Linear(30,1,bias=False)
        nn.init.zeros_(self.obs.weight)
 def forward(self,x,lens):
    q,first,acc=x[:,10270:10273].unbind(1)
    a=acc if self.k==1 else self.hist(x[:,5120:10240]).flatten().sigmoid()*(1-first)
    v=self.main(x[:,:5120]).sigmoid()
    if self.k==3:
        s=Scan.apply(torch.stack([q,a,v[:,0],v[:,1],self.obs(x[:,10240:10270]).flatten()],1),lens)
    else:s=v[:,0]
    return torch.stack([q+(1-q)*a*s,a,s],1)
def loss_fn(x,pr,k):
    y,c,h=x[:,-3:].unbind(1)
    p,a,s=pr.unbind(1)
    def aux(f,t,mask):
        return (F.binary_cross_entropy(f,t,reduction='none')*mask).sum()/mask.sum().clamp_min(1)
    return F.binary_cross_entropy(p,c)+aux(s,c,h*(1-y))+(.5*aux(a,h,1-y) if k>1 else 0)
def train(d):
 init();gate()
 (tr,lens,_),(va,vl,keys)=prepare(d)
 y,c,h=va[:,-3:].cpu().numpy().astype(bool).T
 q=va[:,10270].cpu().numpy().astype(float)
 post=h&~y
 def stats(pr):
    p,a,s=pr.T
    assert np.isfinite(pr).all() and (p>=q-1.e-6).all() and (p<=1+1e-6).all()
    return dict(prefix=auc(p,c,h),state=100*roc_auc_score(c[post],s[post]),history=100*roc_auc_score(h[~y],a[~y]),actual=100*roc_auc_score(c[post],p[post]))
 result=dict(layer=layers[d],positions=len(y),step=auc(q,y,h),arms={})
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
            met=stats(pred);p=pred[:,0]
            rank=(met['prefix'][0],ap(p,c),float(np.log(np.where(c,p,1-p).clip(1e-10,1)).mean()))
            if best is None or rank>best['rank']:
                best=dict(epoch=ep,rank=rank,**met)
                save(dst,dict(model=model.state_dict(),pred=pred,keys=keys,best=best))
            save(ck,dict(ep=ep,best=best,model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,cpu=torch.get_rng_state(),gpu=[]))
            print(d,k,ep,best['epoch'],met['prefix'],flush=True)
    saved=torch.load(dst,map_location='cpu',weights_only=False)
    assert keys==saved['keys'] and saved['best']==best
    p,a,s=saved['pred'].T
    for i,mask in enumerate([np.ones_like(c),c|~h,c|h]):
        assert abs(100*roc_auc_score(c[mask],p[mask])-best['prefix'][i])<1.e-7
    assert abs(100*roc_auc_score(c[post],s[post])-best['state'])<1e-7
    result['arms']['E'+str(k)]=dict(**best,epochs=ep)
    (R/(d+'.partial.json')).write_text(json.dumps(result,allow_nan=False))
 result['verified']=True
 (R/(d+'.json')).write_text(json.dumps(result,allow_nan=False))
 print('VERIFIED',d,flush=True)
if __name__=='__main__':train(sys.argv[1])
