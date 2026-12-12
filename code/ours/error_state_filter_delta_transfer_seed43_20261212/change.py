import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from worker import *
import torch.nn.functional as F

def rollout(logits,start):
    q,r,h=logits.sigmoid().unbind(1)
    g=q.detach()
    i=torch.arange(len(q),device=q.device)
    # Affine transition of (unresolved, ever wrong).
    a=(1-g)*(1-r-h)
    b=(1-g)*h
    c=1-g
    u=v=g
    step=1
    while step<len(q):
        valid=i-start>=step
        def update(old,new):
            return torch.where(valid,new,old)
        u,v,a,b,c=(update(u,u+a*u.roll(step)+b*v.roll(step)),
                   update(v,v+c*v.roll(step)),
                   update(a,a*a.roll(step)),
                   update(b,a*b.roll(step)+b*c.roll(step)),
                   update(c,c*c.roll(step)))
        step*=2
    return torch.stack((q,u),1)

def guard():
    x=torch.randn(24,3,device='cuda',requires_grad=True)
    start=torch.tensor([0]*8+[8]*1+[9]*15,device='cuda')
    y=rollout(x,start)
    p=w=0
    z=[]
    for i,(q,r,h) in enumerate(x.sigmoid()):
        if i in (0,8,9):p=w=0
        g=q.detach()
        p,w=g+(1-g)*(p*(1-r)+w*h),(1-g)*(p*r+w*(1-h))
        z.append(torch.stack([q,p]))
    ref=torch.stack(z)
    torch.testing.assert_close(y,ref)
    a,b=[torch.autograd.grad(t.sum(),x)[0] for t in (y,ref)]
    torch.testing.assert_close(a,b)
    print('forward and backward gate passed')

def expand(x,lens,variant):
    if variant=='control':return x.half()
    start=torch.tensor(np.repeat(np.cumsum([0]+lens[:-1]),lens),device='cuda')
    x=x.float()
    z=x-history(x,lens,.25)
    z[start==torch.arange(len(x),device='cuda')]=0
    if variant=='delta':return torch.cat([x,z],1).half()
    return torch.cat([x,z,z.abs()],1).half()

def groups(lens,order):
    start=np.cumsum([0]+lens[:-1])
    ids=[]
    first=[]
    for j in order:
        first.extend([len(ids)]*lens[j])
        ids.extend(range(start[j],start[j]+lens[j]))
        if len(ids)>=512:
            yield torch.tensor(ids,device='cuda'),torch.tensor(first,device='cuda')
            ids=[]
            first=[]
    if ids:yield torch.tensor(ids,device='cuda'),torch.tensor(first,device='cuda')

def fit(d,variant,res):
    data=[]
    for k in ('train','val'):
        f=L/f'{d}_{k}_47.npy'
        assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
        z=m.Dataset(d,k)
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=expand(torch.from_numpy(np.load(f)).cuda(),lens,variant)
        assert len(x)==sum(lens) and torch.isfinite(x).all()
        data.append((x,lens,torch.tensor(np.stack([z.y,z.c],1),device='cuda',dtype=torch.float32)))
    x,lens,y=data[0]
    val,vlens,_=data[1]
    labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    torch.manual_seed(42)
    net=torch.nn.Linear(x.shape[1],3).cuda()
    with torch.no_grad():net.weight[:,5120:]=0
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(42)
    starts=torch.tensor(np.repeat(np.cumsum([0]+vlens[:-1]),vlens),device='cuda')
    for e in range(1,17):
        for ids,st in groups(lens,rng.permutation(len(lens))):
            opt.zero_grad(set_to_none=True)
            out=rollout(net(x.index_select(0,ids).float()),st)
            loss=2*F.binary_cross_entropy(out.clamp(1e-6,1-1e-6),y.index_select(0,ids))
            loss.backward()
            opt.step()
        if e in (1,2,4,8,12,16):
            with torch.no_grad():
                v=rollout(net(val.float()),starts).cpu().numpy()
                assert np.isfinite(v).all()
                res.setdefault(variant+str(e),{})[d]=metrics(v,d)
    del data
    (R/'change.json').write_text(json.dumps(res))
    print(d,variant,'complete',torch.cuda.max_memory_reserved(),flush=True)

if __name__=='__main__':
    init()
    guard()
    res={}
    for d in D:
        if d=='Science':
            while 'Science' not in json.loads((R/'fusion.json').read_text()).get('local1',{}):
                if time.time()>1797051000:raise TimeoutError()
                time.sleep(4)
        for v in ('control','delta','magnitude'):
            fit(d,v,res)
            torch.cuda.empty_cache()
