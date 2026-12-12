import os,sys,json,hashlib,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import numpy as np
import torch
from state_model import StateModel,native_kernel,marginal_bce,torch_filter,_NativeFilter
def auc(x,y,h):
    a=np.sort(x[y]);v=x[~y]
    z=1-(a.searchsorted(v,'left')+a.searchsorted(v,'right'))/(2*len(a))
    return [float(k*100) for k in (z.mean(),z[~h[~y]].mean(),z[h[~y]].mean())]

layers={'Math':47,'Science':47,'Logic':48,'Multi-hop':48,'Factuality':47}
def gate():
    assert native_kernel() is not None
    x=torch.randn(10,3,dtype=torch.float64,requires_grad=True)
    u,v=_NativeFilter.apply(x,[1,6,3]),torch_filter(x,[1,6,3])
    torch.testing.assert_close(u,v)
    torch.testing.assert_close(*[torch.autograd.grad(t.sum(),x)[0] for t in [u,v]])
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
def load(d):
    from feature_inputs import Inputs,m
    a=Inputs(d,layers[d],['train','val'])
    ret=[]
    for k in ['train','val']:
        z=a.data[k]
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.cat(a.rows[k])
        assert sum(lens)==len(x)==len(z.y)
        keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
        assert np.array_equal(keys,z.keys)
        prior=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
        ret.append((x,lens,np.asarray(z.y,dtype=bool),np.asarray(z.c,dtype=bool),prior))
    return ret
def fit(d,root,ridge,parts):
    t=time.time()
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    (x,lens,y,c,_),(v,vlens,vy,vc,h)=parts
    train=x.split(lens)
    val=v
    def pairs(y,history,lens):
        ix=np.arange(len(y))
        group=np.repeat(np.arange(len(lens)),lens)
        neg=~y & history
        allpairs=[]
        for k in range(1,9):
            same=group[:-k]==group[k:]
            for pos,minus in [(ix[:-k],ix[k:]),(ix[k:],ix[:-k])]:
                mask=same & y[pos] & neg[minus]
                allpairs.append(np.stack([pos[mask],minus[mask]],1))
        return np.concatenate(allpairs)
    history=parts[0][-1]
    targets=[]
    for yy in [y,c]:
        pp=pairs(yy,history,lens)
        assert len(pp)>0 and (yy[pp[:,0]] & ~yy[pp[:,1]] & history[pp[:,1]]).all()
        pos=np.cumsum([0]+lens)
        which=np.searchsorted(pos[1:],pp[:,0],side='right')
        assert np.array_equal(which,np.searchsorted(pos[1:],pp[:,1],side='right'))
        order=np.argsort(which)
        z=torch.as_tensor(pp[order]-pos[which[order],None],device=x.device)
        targets.append(z.split(np.bincount(which,minlength=len(lens)).tolist()))
    ty,tc=[torch.as_tensor(z,dtype=torch.float32,device=x.device).split(lens) for z in (y,c)]
    with torch.random.fork_rng(devices=[]):
        model=StateModel(5120)
        g=torch.Generator().manual_seed(42)
        for m in (model.step,model.recovery,model.reentry):
            for par in (m.weight,m.bias):
                torch.nn.init.uniform_(par,-5120**-.5,5120**-.5,generator=g)
        model=model.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    best=None
    def save(name,state):
        f=root/(d+str(ridge)+name+'.pt')
        tmp=f.with_suffix('.pending')
        torch.save(state,tmp);tmp.replace(f)
    for ep in range(1,101):
        for ids in batches(lens,rng.permutation(len(lens))):
            pack=lambda a:torch.cat([a[j] for j in ids])
            opt.zero_grad(set_to_none=True)
            pred=model.forward_batch(pack(train),[lens[j] for j in ids])
            loss=marginal_bce(pred,pack(ty),pack(tc))
            offset=np.cumsum([0]+[lens[j] for j in ids])
            for col in range(2):
                if ridge==1 and col==0:continue
                pos,neg=torch.cat([targets[col][j]+int(offset[k]) for k,j in enumerate(ids)]).T
                if pos.numel():
                    score=torch.logit(pred[:,col],eps=1e-6)
                    loss=loss+0.25*torch.nn.functional.softplus(score[neg]-score[pos]).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            q,p=model.forward_batch(val,vlens).cpu().numpy().astype(float).T
            assert np.isfinite(q+p).all() and np.all(q<=p+1e-6)
            metrics=[auc(q,vy,h),auc(p,vc,h)]
            ll=np.mean([np.log(np.where(b,a,1-a).clip(1e-10,1)).mean() for a,b in ((q,vy),(p,vc))])
            rank=(float(np.mean([a[0] for a in metrics])),(ap(q,vy)+ap(p,vc))/2,float(ll))
            if best is None or rank>best['rank']:
                best=dict(rank=rank,epoch=ep,metrics=metrics)
                save('best',dict(net=model.state_dict(),best=best,ridge=ridge,domain=d,layer=layers[d],q=q,p=p))
            save('state',dict(net=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),best=best,epoch=ep))
        if ep-best['epoch']>=10:break
    print(d,ridge,ep,'complete',flush=True)
    return dict(pairs=[sum(map(len,ls)) for ls in targets],best=best,epochs=ep,seconds=time.time()-t,peak=torch.cuda.max_memory_reserved())
def execute(d,root):
    a=load(d)
    for ridge in (1,2):
        f=root/(d+str(ridge)+'.json')
        if not f.exists():
            out=fit(d,root,ridge,a)
            f.write_text(json.dumps(out,allow_nan=False))
        torch.cuda.empty_cache()
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    if sys.argv[1]=='pod':
        from worker import R,init
        from concurrent.futures import ThreadPoolExecutor
        init()
        torch.backends.cuda.matmul.allow_tf32=False
        with ThreadPoolExecutor(max_workers=2) as pool:
            fs=[pool.submit(execute,d,R) for d in ['Logic','Factuality','Science']]
            for f in fs:f.result()
    elif sys.argv[1]=='cetus':
        execute(sys.argv[2],Path(sys.argv[3]))
    else:print('CPU check passed')
