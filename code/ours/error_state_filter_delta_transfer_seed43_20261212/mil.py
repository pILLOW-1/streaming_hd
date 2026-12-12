from change import *
class MIL(torch.nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.base=torch.nn.Linear(5120,3)
        self.token=torch.nn.Linear(5120,3,bias=False)
        torch.nn.init.zeros_(self.token.weight)
        self.diff=torch.nn.Linear(5120,3,bias=False) if mode=='motion' else None
        if self.diff is not None:torch.nn.init.zeros_(self.diff.weight)
    def forward(self,x,start):
        pool=x[:,0].float()
        bins=x[:,1:].float()
        loc=self.token(.3*(bins-pool[:,None]))
        if self.diff is not None:
            loc=loc+self.diff(.15*torch.diff(bins,dim=1,prepend=bins[:,:1]))
        score=self.base(pool)+torch.logsumexp(loc,dim=1)-np.log(8.)
        return rollout(score,start)
def run(d,res):
    data=[]
    for k in ('train','val'):
        z=m.Dataset(d,k)
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.empty((len(z.y),9,5120),device='cuda',dtype=torch.float16)
        for i,f in enumerate([L/f'{d}_{k}_47.npy',L/f'bins_{d}_47_{k}.npy']):
            assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
            data_np=np.load(f,mmap_mode='r')
            for j in range(0,len(z.y),2048):
                sl=slice(j,j+2048)
                dest=x[sl,1:] if i else x[sl,0]
                dest.copy_(torch.from_numpy(data_np[sl].copy()))
        assert len(x)==sum(lens) and all(torch.isfinite(b).all() for b in x.split(8192))
        data.append((x,lens,torch.tensor(np.stack([z.y,z.c],1),device='cuda',dtype=torch.float32)))
    x,lens,y=data[0]
    val,vlens,_=data[1]
    labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    for mode in ('localized','motion'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=MIL(mode).cuda()
        opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
        for e in range(1,13):
            for ids,st in groups(lens,rng.permutation(len(lens))):
                opt.zero_grad(set_to_none=True)
                out=net(x.index_select(0,ids),st)
                target=y.index_select(0,ids)
                loss=2*F.binary_cross_entropy(out.clamp(1e-6,1-1e-6),target)
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    v=torch.cat([net(val.index_select(0,ids),st) for ids,st in groups(vlens,range(len(vlens)))]).cpu().numpy()
                    assert np.isfinite(v).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(v,d)
        (R/'mil.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    guard()
    res={}
    for d in D:
        while not (R/'reports'/f'bins_{d}_47_val.json').exists():
            if time.time()>1797051000:raise TimeoutError()
            time.sleep(4)
        run(d,res)
        torch.cuda.empty_cache()
