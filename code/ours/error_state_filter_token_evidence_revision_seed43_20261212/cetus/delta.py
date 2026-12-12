import os,sys,json,time,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np
import torch.nn.functional as F
from pathlib import Path
from worker import init,R,m,Inputs
from pooling import pools
from state_model import StateModel,_NativeFilter,native_kernel,torch_filter,marginal_bce
from sklearn.metrics import roc_auc_score

def before(A,B,lens):
    # M_i = M_{i-1} A_i + B_i. Compose only within trajectories.
    idx=torch.as_tensor(np.repeat(np.arange(len(lens)),lens),device=A.device)
    step=1
    while step<max(lens):
        same=(idx[step:]==idx[:-step])[:,None,None]
        B=torch.cat([B[:step],torch.where(same,B[:-step]@A[step:]+B[step:],B[step:])])
        A=torch.cat([A[:step],torch.where(same,A[:-step]@A[step:],A[step:])])
        step*=2
    return torch.cat([torch.zeros_like(B[:1]),B[:-1]*(idx[1:]==idx[:-1])[:,None,None]])

def residual(k,v,sizes,lens):
    L=len(sizes)
    ids=torch.as_tensor(np.repeat(np.arange(L),sizes),device=k.device)
    inv=torch.as_tensor(sizes,device=k.device,dtype=k.dtype).reciprocal()
    # Aggregate all token writes of the same step in a single matrix.
    def outer(x,y):
        z=x.new_zeros(L,x.size(1),y.size(1))
        for a,b,c in zip(x.split(8192),y.split(8192),ids.split(8192)):
            z.index_add_(0,c,a[:,:,None]*b[:,None,:])
        return z*inv[:,None,None]
    A=torch.eye(k.size(1),device=k.device,dtype=k.dtype)-outer(k,k)
    B=outer(torch.cat([v,k],1),k)
    mem=before(A,B,lens)
    read=torch.cat([(mem.index_select(0,c)@b.unsqueeze(-1)).squeeze(-1) for a,b,c in zip(v.split(8192),k.split(8192),ids.split(8192))])
    pred,cov=read.chunk(2,1)
    return v-pred,ids,(cov*k).sum(1,keepdim=True)

def gate():
    assert native_kernel() is not None
    x=torch.randn(10,3,dtype=torch.float64,requires_grad=True)
    u,v=_NativeFilter.apply(x,[1,6,3]),torch_filter(x,[1,6,3])
    torch.testing.assert_close(u,v)
    torch.testing.assert_close(*[torch.autograd.grad(t.sum(),x)[0] for t in [u,v]])
    sizes=[1,3,4,5,2,1,6,2,3,1]
    k=F.normalize(torch.randn(sum(sizes),6,device=('cpu' if os.getenv('MODE')=='gate' else 'cuda'),dtype=torch.double),dim=1).requires_grad_()
    val=torch.randn_like(k,requires_grad=True)
    a,_,cov= residual(k,val,sizes,[1,6,3])
    out=[];covers=[]
    for i,(x,y) in enumerate(zip(k.split(sizes),val.split(sizes))):
        if i in (0,1,7):M=k.new_zeros(6,6);C=M
        delta=y-x@M.T
        out.append(delta)
        covers.append(((x@C.T)*x).sum(1,keepdim=True))
        C=C+(x-x@C.T).T@x/len(x)
        M=M+delta.T@x/len(x)
    b=torch.cat(out)
    torch.testing.assert_close(cov,torch.cat(covers))
    a=a+cov;b=b+torch.cat(covers)
    torch.testing.assert_close(a,b)
    for g,h in zip(*[torch.autograd.grad(z.square().sum(),(k,val)) for z in [a,b]]):
        torch.testing.assert_close(g,h)
    print('SCAN_AND_GRAD_PASS',flush=True)

class Net(StateModel):
    def __init__(self):
        super().__init__(5120)
        self.kv=torch.nn.Linear(5120,64,bias=False)
        self.score=torch.nn.Parameter(torch.randn(3,129)*0.02)
        self.read=torch.nn.Parameter(torch.zeros(3,129))
    def run(self,e,tokens,sizes,lens):
        heads=(self.step,self.recovery,self.reentry)
        raw=F.linear(e,torch.cat([h.weight for h in heads]),torch.cat([h.bias for h in heads]))
        k,v=self.kv(tokens.float()).chunk(2,1)
        err,ids,cov=residual(F.normalize(k,dim=1),v,sizes,lens)
        pred=v-err
        err=torch.cat([v,pred,err,v*pred,cov],1)
        z=F.linear(err,self.score)
        idx=ids[:,None].expand(-1,3)
        mx=z.new_full((len(e),3),-torch.inf).scatter_reduce_(0,idx,z.detach(),'amax')
        a=(z-mx[ids]).exp()
        total=z.new_zeros(len(e),3).index_add_(0,ids,a)
        extra=z.new_zeros(len(e),3).index_add_(0,ids,a*F.linear(err,self.read))/total
        return _NativeFilter.apply(raw+extra,lens)

def packdata(inp,part):
    z=inp.data[part]
    rows=inp.rows[part]
    lens=[len(sz) for _,sz in rows]
    keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
    assert len(set(keys))==sum(lens)==len(z.y) and np.array_equal(keys,z.keys)
    h=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
    es=[]
    for block,sz in rows:
        cuts=np.cumsum([0]+sz).tolist()
        vis=(np.asarray(block,dtype=np.uint32)<<16).view(np.float32)
        es.append(torch.from_numpy(pools(vis,list(zip(cuts[:-1],cuts[1:])),0,('step_exp',))['step_exp']).cuda())
    yt,ct=[np.asarray(t,dtype=bool) for t in (z.y,z.c)]
    labels=torch.as_tensor(np.stack([yt,ct],1),device='cuda',dtype=torch.float32).split(lens)
    return rows,lens,es,labels,yt,ct,h,keys

def predict(net,data,ids):
    rows,lens,es,labels=data[:4]
    xs=np.concatenate([rows[j][0] for j in ids])
    tokens=torch.from_numpy(xs.view(np.int16)).view(torch.bfloat16).cuda()
    sz=[v for j in ids for v in rows[j][1]]
    p=net.run(torch.cat([es[j] for j in ids]),tokens,sz,[lens[j] for j in ids])
    return p,torch.cat([labels[j] for j in ids])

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
def auc_ev(v,t):
    a=np.sort(v[t])
    return 100*(1-(a.searchsorted(v[~t],'left')+a.searchsorted(v[~t],'right')).mean()/(2*len(a)))
def train(dom):
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    torch.manual_seed(42)
    net=Net().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(42)
    ck=R/(dom+'.state.pt')
    best=None
    start=1
    if ck.exists():
        item=torch.load(ck,weights_only=False)
        net.load_state_dict(item['net'])
        opt.load_state_dict(item['opt'])
        rng.bit_generator.state=item['rng']
        best=item['best'];torch.set_rng_state(item['torch_rng']);torch.cuda.set_rng_state_all(item['cuda'])
        start=item['ep']+1
    a=Inputs(dom,layers[dom],['train','val'])
    train,val=[packdata(a,part) for part in ('train','val')]
    _,lens,_,_,y,c,h,keys=val
    print('READY',dom,len(y),flush=True)
    history=[]
    for ep in range(start,101):
        t=time.time()
        net.train()
        for ids in batches(train[1],rng.permutation(len(train[1]))):
            opt.zero_grad(set_to_none=True)
            prob,lab=predict(net,train,ids)
            loss=marginal_bce(prob[:,:2],lab[:,0],lab[:,1])
            old=[];hist=[]
            for seq in lab[:,1].split([train[1][j] for j in ids]):
                past=F.pad(seq[:-1],(1,0))
                old.append(past);hist.append(past.cummax(0).values)
            u=torch.cat(old).bool()
            r=torch.cat(hist).bool()&~u
            for col,risk,target in [(2,u,1-lab[:,1]),(3,r,lab[:,1])]:
                mask=risk&(lab[:,0]==0)
                aux=F.binary_cross_entropy(prob[:,col],target,reduction='none')
                loss=loss+.1*(aux*mask).sum()/mask.sum().clamp_min(1)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            q,p,rho,eta=torch.cat([predict(net,val,ids)[0] for ids in batches(lens,range(len(lens)))]).cpu().numpy().astype(float).T
            assert np.isfinite(q+p).all() and np.all(q<=p+1e-6)
            metrics=[auc(q,y,h),auc(p,c,h)]
            old=np.roll(c,1);old[np.cumsum([0]+lens[:-1])]=False
            U=old&~y;Re=h&~old&~y
            events=[100*roc_auc_score(~c[U],rho[U]),100*roc_auc_score(c[Re],eta[Re])]
            ll=np.mean([np.log(np.where(b,a,1-a).clip(1e-10,1)).mean() for a,b in ((q,y),(p,c))])
            rank=(float(np.mean([a[0] for a in metrics])),(ap(q,y)+ap(p,c))/2,float(ll))
            if best is None or rank>tuple(best['rank']):
                best=dict(rank=rank,epoch=ep,metrics=metrics,events=events)
                save(R/(dom+'.best.pt'),dict(net=net.state_dict(),domain=dom,layer=layers[dom],best=best,q=q,p=p,keys=keys,rho=rho,eta=eta))
            save(ck,dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,ep=ep,best=best,torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
            print('EPOCH',dom,ep,round(time.time()-t,2),best['epoch'],metrics,'peak',torch.cuda.max_memory_reserved(),flush=True)
            history.append([ep,metrics])
            if ep-best['epoch']>=10:break
    saved=torch.load(R/(dom+'.best.pt'),map_location='cpu',weights_only=False)
    assert list(saved['keys'])==keys
    for k,(yy,sc) in enumerate([(y,saved['q']),(c,saved['p'])]):
        for i,mask in enumerate([np.ones_like(yy),yy|~h,yy|h]):
            assert abs(100*roc_auc_score(yy[mask],sc[mask])-best['metrics'][k][i])<1e-7
    for idx,(field,mask,target) in enumerate([('rho',U,~c),('eta',Re,c)]):
        assert abs(auc_ev(saved[field][mask],target[mask])-best['events'][idx])<1e-6
    (R/(dom+'.json')).write_text(json.dumps(dict(best=best,epochs=ep,verified=True,layer=layers[dom],positions=len(y),tokens=a.proof[-1]['retained_tokens']),allow_nan=False))
    print('VERIFIED',dom,flush=True)
if __name__=='__main__':
    train(sys.argv[1])
