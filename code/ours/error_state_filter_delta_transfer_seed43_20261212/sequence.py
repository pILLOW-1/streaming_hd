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
    for mode in ('event','balanced','within'):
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
                if mode=='balanced':
                    local=local*(1+3*target[:,0])
                loss=(local+prefix).mean()
                if mode=='within':
                    scores=torch.stack([logits[:,0],torch.logit(out[:,1],eps=1e-5)],1)
                    mask=(st[:,None]==st[None,:])[:,:,None] & (target[:,None,:]>target[None,:,:])
                    loss=loss+.1*(F.softplus(scores[None,:,:]-scores[:,None,:])*mask).sum()/mask.sum().clamp_min(1)
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    v=net(val,starts)[0].cpu().numpy()
                    assert np.isfinite(v).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(v,d)
        (R/'sequence.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    guard()
    res={}
    for d in D:
        run(d,res)
        torch.cuda.empty_cache()
