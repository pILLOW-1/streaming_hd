from change import *

def build(d,k):
    f=L/f'views_{d}_47_{k}.npy'
    assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
    raw=np.load(f,mmap_mode='r')
    f=L/f'{d}_{k}_47.npy'
    assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
    pool=np.load(f,mmap_mode='r')
    x=torch.empty((len(pool),4,5120),device='cuda',dtype=torch.float16)
    for i in range(0,len(pool),1024):
        sl=slice(i,i+1024)
        e=torch.from_numpy(pool[sl].copy()).cuda()
        first,last,avg,sd,peak=torch.from_numpy(raw[sl].copy()).cuda().float().unbind(1)
        x[sl]=torch.stack([e,avg-e,last-first,sd],1)
    z=m.Dataset(d,k)
    lens=[len(r['retained_original_step_ids']) for r in z.records]
    assert len(x)==sum(lens) and torch.isfinite(x).all()
    if k=='val':labels[d]=z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool)
    return x,lens,torch.tensor(np.stack([z.y,z.c],1),device='cuda',dtype=torch.float32)

class Detector(torch.nn.Module):
    def __init__(self,scale,mode):
        super().__init__()
        self.mode=mode
        self.head=torch.nn.Linear(5120,3)
        self.contrast=torch.nn.Linear(3*5120,3,bias=False)
        torch.nn.init.zeros_(self.contrast.weight)
        self.scale=scale
        self.reader=torch.nn.Linear(6,3,bias=False)
        torch.nn.init.zeros_(self.reader.weight)

    def forward(self,x,start):
        local=self.head(x[:,0].float())
        logits=local+self.contrast((x[:,1:].float()*self.scale).flatten(1))
        if self.mode=='memory':
            q=logits[:,0:1].detach().sigmoid()
            v=logits.detach().sigmoid()
            a=1-q
            state=q*v
            i=torch.arange(len(x),device='cuda')
            j=1
            while j<len(x):
                valid=(i-start>=j)[:,None]
                state,a=torch.where(valid,state+a*state.roll(j,0),state),torch.where(valid,a*a.roll(j,0),a)
                j*=2
            m=torch.where((i>start)[:,None],state.roll(1,0),0.)
            logits=logits+self.reader(torch.cat([m,m*v],1))
        return rollout(logits,start)

def run(d,res):
    x,lens,y=build(d,'train')
    v,vlens,_=build(d,'val')
    rms=sum(z.float().square().sum((0,2)) for z in x.split(512)).sqrt()
    scale=(.15*rms[0]/rms[1:].clamp_min(1e-5)).view(1,3,1)
    starts=torch.tensor(np.repeat(np.cumsum([0]+vlens[:-1]),vlens),device='cuda')
    for mode in ('contrast','memory'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=Detector(scale,mode).cuda()
        opt=torch.optim.Adam([dict(params=net.head.parameters()),dict(params=net.contrast.parameters()),dict(params=net.reader.parameters(),lr=.01,weight_decay=0.)],lr=.001,weight_decay=.01)
        for e in range(1,13):
            for ids,st in groups(lens,rng.permutation(len(lens))):
                opt.zero_grad(set_to_none=True)
                out=net(x.index_select(0,ids),st)
                loss=2*F.binary_cross_entropy(out.clamp(1e-6,1-1e-6),y.index_select(0,ids))
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    pred=net(v,starts).cpu().numpy()
                    assert np.isfinite(pred).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(pred,d)
        (R/'single.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    guard()
    res={}
    for d in D:
        if d=='Science':
            while 'Science' not in json.loads((R/'change.json').read_text()).get('magnitude16',{}):
                if time.time()>1797050890:raise TimeoutError()
                time.sleep(5)
        run(d,res)
        torch.cuda.empty_cache()
