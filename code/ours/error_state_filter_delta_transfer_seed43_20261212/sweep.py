from change import *
class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.local=torch.nn.Linear(5120,3)
        self.memory=torch.nn.Linear(18,3,bias=False)
        torch.nn.init.zeros_(self.memory.weight)
    def forward(self,x,start):
        logits=self.local(x)
        v=logits.sigmoid().detach()
        i=torch.arange(len(v),device=v.device)
        a=torch.tensor([.75,.2,.025],device=v.device)[None,:,None]
        mem=a*v[:,None,:]
        j=1
        while j<len(x):
            mem=mem+torch.where((i-start>=j)[:,None,None],(1-a)**j*mem.roll(j,0),0.)
            j*=2
        prior=torch.where((i>start)[:,None,None],mem.roll(1,0),0.)
        read=torch.cat([prior,prior*(v[:,None,:]-prior)],2).flatten(1)
        z=logits+self.memory(read)
        return rollout(z,start),z

def run(d,res):
    data=[]
    for k in ('train','val'):
        f=L/f'{d}_{k}_47.npy'
        assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
        z=m.Dataset(d,k)
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.from_numpy(np.load(f)).cuda()
        assert len(x)==sum(lens) and torch.isfinite(x).all()
        data.append((x,lens,torch.tensor(np.stack([z.y,z.c],1),device='cuda',dtype=torch.float32)))
    x,lens,y=data[0]
    val,vlens,_=data[1]
    labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    starts=torch.tensor(np.repeat(np.cumsum([0]+vlens[:-1]),vlens),device='cuda')
    for mode in ('focal','hard','strata'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=Detector().cuda()
        opt=torch.optim.Adam([dict(params=net.local.parameters()),dict(params=net.memory.parameters(),lr=.025,weight_decay=0.)],lr=.001,weight_decay=.01)
        for e in range(1,13):
            for ids,st in groups(lens,rng.permutation(len(lens))):
                opt.zero_grad(set_to_none=True)
                out,logits=net(x.index_select(0,ids),st)
                target=y.index_select(0,ids)
                local=F.binary_cross_entropy_with_logits(logits[:,0],target[:,0],reduction='none')
                prefix=F.binary_cross_entropy(out[:,1].clamp(1e-6,1-1e-6),target[:,1],reduction='none')
                if mode=='focal':
                    local=local*(1-(-local).exp())
                if mode in ('hard','strata'):
                    # Targets only determine the auxiliary objective, never the forward pass.
                    score=logits[:,0]
                    pos=target[:,0]>0
                    pair=F.softplus(score[None,:]-score[:,None])
                    mask=pos[:,None]&(~pos)[None,:]
                    if mode=='strata':
                        idx=torch.arange(len(st),device='cuda')
                        last=torch.where(target[:,1]>0,idx,-1).cummax(0).values
                        post=(idx>st)&(last.roll(1)>=st)
                        masks=[mask&post[None,:],mask&~post[None,:]]
                    else:
                        masks=[mask]
                    ranking=sum((pair*b).sum()/b.sum().clamp_min(1) for b in masks)/len(masks)
                    local=local+.05*ranking
                loss=(local+prefix).mean()
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    v=net(val,starts)[0].cpu().numpy()
                    assert np.isfinite(v).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(v,d)
        (R/'sweep.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    guard()
    res={}
    for d in D:
        if d=='Science':
            while not (R/'depth.json').exists() or 'Science' not in json.loads((R/'depth.json').read_text()).get('difference12',{}):
                if time.time()>1797051000:raise TimeoutError()
                time.sleep(4)
        run(d,res)
        torch.cuda.empty_cache()
