from change import *
from depthcache import DEPTH

def duration(z,start):
    q,fast,slow,eta=z.sigmoid().unbind(1)
    g=q.detach()
    zero=torch.zeros_like(g)
    a=(1-g[:,None,None])*torch.stack([zero,zero,eta,1-fast,1-slow,zero,fast,slow,1-eta],1).view(-1,3,3)
    state=torch.stack([g,zero,zero],1)
    i=torch.arange(len(q),device=q.device)
    j=1
    while j<len(q):
        mask=(i-start>=j)[:,None]
        state=torch.where(mask,state+torch.bmm(a,state.roll(j,0).unsqueeze(2)).squeeze(2),state)
        a=torch.where(mask.unsqueeze(2),torch.bmm(a,a.roll(j,0)),a)
        j*=2
    return torch.stack([q,state[:,0]+state[:,1]],1)

def check():
    x=torch.randn(25,3,device='cuda',requires_grad=True)
    st=torch.tensor([0]*12+[12]*13,device='cuda')
    a=rollout(x,st)
    b=duration(x[:,[0,1,1,2]],st)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(*[torch.autograd.grad(t.sum(),x)[0] for t in (a,b)])
    print('duration reduction passed')

class Filter(torch.nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.step=torch.nn.Linear(5120,1)
        self.events=torch.nn.Linear(5120,2 if mode=='split' else 3)
        self.mode=mode
        self.diff=torch.nn.Linear(5120,1,bias=False)
        torch.nn.init.zeros_(self.diff.weight)
    def forward(self,x,start):
        current,other=x.split(5120,1)
        q=self.step(current)
        if self.mode=='difference':
            q=q+self.diff(.25*(other-current))
        z=torch.cat([q,self.events(other)],1)
        return rollout(z,start) if self.mode=='split' else duration(z,start)

def run(d,res):
    data=[]
    for k in ('train','val'):
        z=m.Dataset(d,k)
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.empty((len(z.y),10240),device='cuda')
        for i,l in enumerate((47,DEPTH[d])):
            f=L/f'{d}_{k}_{l}.npy'
            assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
            x[:,i*5120:(i+1)*5120].copy_(torch.from_numpy(np.load(f)))
        assert len(x)==sum(lens) and torch.isfinite(x).all()
        data.append((x,lens,torch.tensor(np.stack([z.y,z.c],1),device='cuda',dtype=torch.float32)))
    x,lens,y=data[0]
    val,vlens,_=data[1]
    labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    starts=torch.tensor(np.repeat(np.cumsum([0]+vlens[:-1]),vlens),device='cuda')
    for mode in ('split','duration','difference'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=Filter(mode).cuda()
        opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
        for e in range(1,13):
            for ids,st in groups(lens,rng.permutation(len(lens))):
                opt.zero_grad(set_to_none=True)
                out=net(x.index_select(0,ids),st)
                loss=2*F.binary_cross_entropy(out.clamp(1e-6,1-1e-6),y.index_select(0,ids))
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    v=net(val,starts).cpu().numpy()
                    assert np.isfinite(v).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(v,d)
        (R/'depth.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    check()
    res={}
    for d in reversed(D):
        while not (R/'reports'/f'{d}_val_{DEPTH[d]}.json').exists():
            if time.time()>1797050550:raise TimeoutError()
            time.sleep(4)
        run(d,res)
        torch.cuda.empty_cache()
