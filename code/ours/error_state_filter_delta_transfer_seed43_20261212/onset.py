from change import *
def onset(z,start,disable=False):
    q,r,h,jump=z.sigmoid().unbind(1)
    if disable:jump=jump*0
    g=q.detach()
    i=torch.arange(len(q),device=q.device)
    # Affine dynamics for unresolved and ever positive.
    a=(1-g)*(1-r-h)
    b=(1-g)*(h-jump)
    c=(1-g)*(1-jump)
    u=v=g+(1-g)*jump
    step=1
    while step<len(q):
        valid=i-start>=step
        def update(old,new):return torch.where(valid,new,old)
        u,v,a,b,c=(update(u,u+a*u.roll(step)+b*v.roll(step)),
                   update(v,v+c*v.roll(step)),update(a,a*a.roll(step)),
                   update(b,a*b.roll(step)+b*c.roll(step)),update(c,c*c.roll(step)))
        step*=2
    return torch.stack((q,u),1)
def test():
    z=torch.randn(18,4,device='cuda',requires_grad=True)
    start=torch.tensor([0]*5+[5]*13,device='cuda')
    torch.testing.assert_close(onset(z,start,True),rollout(z[:,:3],start))
    p=w=0
    rows=[]
    for i,(q,r,h,j) in enumerate(z.sigmoid()):
        if i in (0,5):p=w=0
        g=q.detach()
        p,w=g+(1-g)*(p*(1-r)+w*h+(1-p-w)*j),(1-g)*(p*r+w*(1-h))
        rows.append(torch.stack([q,p]))
    a,b=torch.stack(rows),onset(z,start)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(*[torch.autograd.grad(t.sum(),z)[0] for t in (a,b)])
    print('onset checks passed')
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
    for mode in ('indirect','direct','decouple'):
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        net=torch.nn.Linear(5120,4).cuda()
        with torch.no_grad():
            net.weight[3].zero_()
            net.bias[3].fill_(-6)
        opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
        for e in range(1,13):
            for ids,st in groups(lens,rng.permutation(len(lens))):
                opt.zero_grad(set_to_none=True)
                logits=net(x.index_select(0,ids))
                out=onset(logits,st)
                target=y.index_select(0,ids)
                local=F.binary_cross_entropy_with_logits(logits[:,0],target[:,0],reduction='none')
                prefix=F.binary_cross_entropy(out[:,1].clamp(1e-6,1-1e-6),target[:,1],reduction='none')
                loss=(local+prefix).mean()
                if mode!='indirect':
                    idx=torch.arange(len(st),device='cuda')
                    last=torch.where(target[:,1]>0,idx,-1).cummax(0).values
                    risk=((idx==st)|(last.roll(1)<st))&(target[:,0]==0)
                    aux=F.binary_cross_entropy_with_logits(logits[:,3],target[:,1],reduction='none')
                    loss=loss+(aux*risk).sum()/risk.sum().clamp_min(1)
                if mode=='decouple':
                    pos=target[:,0]>0
                    score=logits[:,0]
                    mask=pos[:,None]&~pos[None,:]
                    loss=loss+.05*(F.softplus(score[None,:]-score[:,None])*mask).sum()/mask.sum().clamp_min(1)
                loss.backward()
                opt.step()
            if e in (1,2,4,8,12):
                with torch.no_grad():
                    v=onset(net(val),starts).cpu().numpy()
                    assert np.isfinite(v).all()
                    res.setdefault(mode+str(e),{})[d]=metrics(v,d)
        (R/'onset.json').write_text(json.dumps(res))
        print(d,mode,'done',flush=True)
if __name__=='__main__':
    init()
    test()
    res={}
    for d in D:
        run(d,res)
        torch.cuda.empty_cache()
