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
def load(d,read_layer):
    from feature_inputs import Inputs,m
    a=Inputs(d,read_layer,['train','val'])
    ret=[]
    for k in ['train','val']:
        z=a.data[k]
        lens=[len(r['retained_original_step_ids']) for r in z.records]
        x=torch.cat(a.rows[k])
        assert sum(lens)==len(x)==len(z.y)
        keys=[r['sample_id']+':'+str(j) for r in z.records for j in r['retained_original_step_ids']]
        assert np.array_equal(keys,z.keys)
        prior=np.concatenate([np.maximum.accumulate([False]+r['prefix_hallucination'][:-1]) for r in z.records]).astype(bool)
        ret.append((x,lens,np.asarray(z.y,dtype=bool),np.asarray(z.c,dtype=bool),prior,keys))
    return ret
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from worker import init,R
def shift(x,lens):
    a=np.roll(x,1)
    start=np.cumsum([0]+lens[:-1])
    a[start]=0
    return a
def diagnostics(pred,part):
    _,lens,y,c,h,keys=part
    b,q,p,r=pred
    old=shift(c,lens)
    nofirst=np.ones(len(y),bool)
    nofirst[np.cumsum([0]+lens[:-1])]=False
    U=old&~y
    def score(x,target,mask):
        return float(100*roc_auc_score(target[mask],x[mask]))
    out={}
    if b is not None:
        out['back']=score(b,old,nofirst)
        out['back_clean_now']=score(b,old,nofirst&~c)
    if r is not None:out['correction']=score(r,~c,U)
    if q is not None:
        out['step']=auc(q,y,h)
        recent=shift(y,lens)
        out['step_recent']=score(q,y,y|recent)
    if p is not None:
        out['prefix']=auc(p,c,h)
        out['active_recovered']=score(p,c,h&~y)
        out['lag']=score(shift(p,lens),old,nofirst)
        # Compare active against recovered at the same number of earlier positive Prefix steps.
        counts=np.concatenate([np.r_[0,w.cumsum()[:-1]] for w in np.split(c,np.cumsum(lens)[:-1])])
        assert np.array_equal(h,counts>0)
        mask=h&~y
        idx=np.flatnonzero(mask)
        ii=idx[np.argsort(counts[idx])]
        numerator=denom=0
        for g in np.split(ii,np.where(np.diff(counts[ii]))[0]+1):
            pos=np.sort(p[g][c[g]])
            neg=p[g][~c[g]]
            if len(pos)*len(neg):
                numerator+=(len(pos)-.5*(pos.searchsorted(neg,'left')+pos.searchsorted(neg,'right'))).sum()
                denom+=len(pos)*len(neg)
        out['matched_state']=float(100*numerator/denom)
        out['matched_pairs']=int(denom)
    return out
def reference(dom,part):
    f=R.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/dom/'CurrentStepFilterWD1e2'
    meta=json.loads((f/'FROZEN.json').read_text())
    path=f/('layer_%02d'%layers[dom])/'val.npz'
    assert meta['layer']==layers[dom] and hashlib.sha256(path.read_bytes()).hexdigest()==meta['val_prediction_sha256']
    _,lens,y,c,h,keys=part
    with np.load(path,allow_pickle=False) as ar:
        assert all(np.array_equal(ar[k],v) for k,v in [('position_id',keys),('y',y),('c',c)])
        q,u,_=ar['probability'].astype(float).T
        p=q+u
        return diagnostics((shift(p,lens),q,p,ar['rho'] if 'rho' in ar else None),part)
from torch import nn

def make_oof(d,part,epoch,orig):
    x,lens,y,c,h,_=part
    ix=torch.arange(len(x),device=x.device).split(lens)
    ys=torch.tensor(y,dtype=torch.float32,device=x.device)
    cs=torch.tensor(c,dtype=torch.float32,device=x.device)
    oof=torch.full_like(orig,float('nan'))
    folds=np.array_split(np.random.default_rng(43).permutation(len(lens)),5)
    assert sorted(np.concatenate(folds).tolist())==list(range(len(lens)))
    for i,fold in enumerate(folds):
        keep=np.setdiff1d(np.arange(len(lens)),fold)
        assert not set(keep)&set(fold)
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        m=StateModel(x.shape[1]).cuda()
        opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.01)
        dest=R/f'{d}.fold{i}.pt'
        start=0
        if dest.exists():
            tmp=torch.load(dest,weights_only=False)
            m.load_state_dict(tmp['model']);opt.load_state_dict(tmp['opt']);start=tmp['epoch']
            rng.bit_generator.state=tmp['rng'];torch.set_rng_state(tmp['cpu']);torch.cuda.set_rng_state_all(tmp['cuda'])
        for ep in range(start,epoch):
            for ids in batches(lens,rng.permutation(keep)):
                ii=torch.cat([ix[k] for k in ids])
                opt.zero_grad(set_to_none=True)
                pr=m.forward_batch(x[ii],[lens[k] for k in ids])
                loss=marginal_bce(pr,ys[ii],cs[ii])
                loss.backward();opt.step()
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),epoch=ep+1,rng=rng.bit_generator.state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),dest.with_suffix('.pending'))
            dest.with_suffix('.pending').replace(dest)
        with torch.no_grad():
            ii=torch.cat([ix[k] for k in fold])
            assert torch.isnan(oof[ii]).all()
            oof[ii]=m.forward_batch(x[ii],[lens[k] for k in fold])
        print(d,'fold',i,'epochs',epoch,flush=True)
    assert torch.isfinite(oof).all()
    stat={k:[auc(v[:,j].detach().cpu().numpy(),target,h)[0] for j,target in enumerate([y,c])] for k,v in [('fit',orig),('oof',oof)]}
    (R/(d+'.gap.json')).write_text(json.dumps(stat,allow_nan=False))
    return oof
def get_data(d):
    parts=load(d,layers[d])
    source=R.parent/'error_state_filter_anchored_profile_logic_fact_seed43_20261212'
    assert json.loads((source/(d+'.json')).read_text())['verified']
    pf=source/(d+'.profile.pt')
    assert hashlib.sha256((Path(__file__).parent/'SPLIT.json').read_bytes()).hexdigest()==hashlib.sha256((Path(__file__).parent.parent/source.name/'SPLIT.json').read_bytes()).hexdigest()
    feats=torch.load(pf,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in feats)
    print(d,'profile',hashlib.sha256(pf.read_bytes()).hexdigest(),flush=True)
    root=R.parent/'error_state_filter_current_step_wd1e2_seed43_20261209'/d/'CurrentStepFilterWD1e2'/('layer_%02d'%layers[d])
    rec=json.loads((root/'DONE.json').read_text())
    assert hashlib.sha256((root/'best.pt').read_bytes()).hexdigest()==rec['checkpoint_sha256']
    model=StateModel(5120).cuda()
    model.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True))
    with torch.no_grad():
        x,ll=parts[0][:2]
        train=model.forward_batch_events(x,ll)[:,:2]
    train=make_oof(d,parts[0],rec['epoch'],train)
    ref=reference(d,parts[1])
    with np.load(root/'val.npz',allow_pickle=False) as f:
        q,u,_=f['probability'].astype(float).T
        val=torch.tensor(np.stack((q,q+u),1),dtype=x.dtype,device=x.device)
    out=[]
    for z,ft,pair in zip(parts,feats,[train,val]):
        assert ft.shape==(len(pair),79) and torch.isfinite(ft).all()
        q,p=pair.unbind(1)
        k=((p-q)/(1-q).clamp_min(1e-7)).clamp(0,1)
        inp=torch.cat([torch.logit(torch.stack([q,k],1),eps=1.e-6),ft.cuda()],1)
        out.append((inp,*z[1:]))
    return out,ref

def previous(t,lens):
 v=t.roll(1,0)
 v[np.cumsum([0]+list(lens[:-1]))]=0
 return v

class Model(nn.Module):
 def __init__(self,width,arm):
    super().__init__()
    self.arm=arm
    self.h=nn.Linear(24 if arm=='recurrent' else 2*width,1,bias=False)
    if arm=='recurrent':self.gru=nn.GRU(width,24,batch_first=True)
    self.step=nn.Linear(2*width,1,bias=False)
    nn.init.zeros_(self.step.weight)
    nn.init.zeros_(self.h.weight)
 def forward(self,x,lens):
    features=torch.cat([x[:,:2]/5,x[:,2:]],1)
    if self.arm=='recurrent':
        pad=nn.utils.rnn.pad_sequence(features.split(lens),batch_first=True)
        y=self.gru(pad)[0]
        m=torch.arange(y.shape[1],device=x.device)[None,:]<torch.tensor(lens,device=x.device)[:,None]
        z=y[m]
    else:
        z=torch.cat([features,features-previous(features,lens)],1)
    a=(x[:,0]+self.step(torch.cat([features,features-previous(features,lens)],1)).flatten()).sigmoid()
    b=(x[:,1]+self.h(z).flatten()).sigmoid()
    b=b.masked_fill(x[:,1]<-13.7,0.)
    return torch.stack([a,a.detach()+(1-a.detach())*b],1)

def gate():
 for arm in ['linear','recurrent']:
    x=torch.randn(8,81,device='cuda')
    m=Model(81,arm).cuda()
    q,k=x[:,:2].sigmoid().unbind(1)
    torch.testing.assert_close(m(x,[4,1,3]),torch.stack([q,q+(1-q)*k],1))
    nn.init.normal_(m.h.weight,std=.05)
    y=m(x,[4,1,3])
    torch.testing.assert_close(y[4:],m(x[4:],[1,3]))
    torch.testing.assert_close(y[:2],m(x[:2],[2]))
    y[:,1].sum().backward()
    assert not m.step.weight.grad.any() and m.h.weight.grad.norm()>0
 print('PASS base reduction, causal reset and output gradients',flush=True)
def matched(p,sizes,masks):
    losses=[]
    for score,(pos,neg) in zip(p.split(sizes),masks):
        if not len(pos) or not len(neg):continue
        z=torch.logit(score,eps=1e-6)
        losses.append(F.softplus(z[neg][None,:]-z[pos][:,None]).mean())
    return torch.stack(losses).mean() if losses else p.sum()*0

def within(p,vl,y,c,h):
    means=[]
    for idx in np.split(np.arange(len(c)),np.cumsum(vl)[:-1]):
        u=idx[(~y[idx])&(h[idx]|c[idx])]
        if len(np.unique(c[u]))==2:means.append(roc_auc_score(c[u],p[u]))
    assert len(means) in (28,42)
    return float(100*np.mean(means))

def fit(d,parts,arm,ref):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    x,lens,y,c,h,_=parts[0]
    v,vl,vy,vc,vh,keys=parts[1]
    masks=[]
    for idx in np.split(np.arange(len(c)),np.cumsum(lens)[:-1]):
        masks.append(tuple(torch.as_tensor(np.flatnonzero((~y[idx])&h[idx]&(c[idx]==k)),device=x.device) for k in [True,False]))
    tx=x.split(lens);vv=v.split(vl)
    ys=torch.as_tensor(y,device=x.device).split(lens)
    cs=torch.as_tensor(c,device=x.device).split(lens)
    model=Model(x.shape[1],arm).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    root=R/(d+arm)
    best=None;start=1;curve=[]
    def save(path,obj):
        tmp=path.with_suffix('.pending')
        torch.save(obj,tmp)
        tmp.replace(path)
    if root.with_suffix('.pt').exists():
        r=torch.load(root.with_suffix('.pt'),weights_only=False)
        model.load_state_dict(r['net']);opt.load_state_dict(r['opt'])
        rng.bit_generator.state=r['rng'];best=r['best'];curve=r['curve'];start=r['epoch']+1
        torch.set_rng_state(r['torch_rng']);torch.cuda.set_rng_state_all(r['cuda'])
    ep=start-1
    while ep<100 and (best is None or ep-best['epoch']<10):
        ep+=1
        for ids in batches(lens,rng.permutation(len(lens))):
            pack=lambda a:torch.cat([a[i] for i in ids])
            opt.zero_grad(set_to_none=True)
            cc=pack(cs)
            pr=model(pack(tx),[lens[i] for i in ids])
            loss=F.binary_cross_entropy(pr[:,0],pack(ys).float())+F.binary_cross_entropy(pr[:,1],cc.float())
            loss=loss+.1*matched(pr[:,1],[lens[i] for i in ids],[masks[i] for i in ids])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=torch.cat([model(torch.cat([vv[i] for i in ids]),[vl[i] for i in ids]) for ids in batches(vl,range(len(vl)))])
            q,p=pred.double().cpu().numpy().T
            assert np.isfinite(q+p).all() and (q<=p+1e-6).all()
            pairs=[(q,vy),(p,vc)]
            rank=tuple(float(np.mean(vals)) for vals in zip(*[(auc(x,t,vh)[0],ap(x,t),np.log(np.where(t,x,1-x).clip(1e-10,1)).mean()) for x,t in pairs]))
            curve.append(dict(epoch=ep,step=auc(q,vy,vh),prefix=auc(p,vc,vh)))
            ds,dp=[[cur-base for cur,base in zip(curve[-1][key],ref[key])] for key in ['step','prefix']]
            feasible=ds[0]>=-1e-5 and ds[2]>=-.05 and min(ds[1],dp[1])>=-1 and dp[0]>0 and dp[2]>0
            rank=(int(feasible), dp[0]+0.5*dp[2] if feasible else 0., *rank)
            if best is None or rank>best['rank']:
                best=dict(rank=rank,epoch=ep)
                save(root.with_suffix('.best.pt'),dict(net=model.state_dict(),best=best,pred=(q,p),keys=keys,y=vy,c=vc))
            save(root.with_suffix('.pt'),dict(net=model.state_dict(),opt=opt.state_dict(),curve=curve,rng=rng.bit_generator.state,best=best,epoch=ep,torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
            print(d,ep,rank[0],best['epoch'],arm,time.time(),flush=True)
    obj=torch.load(root.with_suffix('.best.pt'),map_location='cpu',weights_only=False)
    assert obj['best']==best and np.array_equal(obj['keys'],keys) and np.array_equal(obj['y'],vy) and np.array_equal(obj['c'],vc)
    q,p=obj['pred']
    metrics=diagnostics((None,q,p,None),parts[1])
    for task,sc,t in [('step',q,vy),('prefix',p,vc)]:
        for j,mask in enumerate([np.ones_like(t),t|~vh,t|vh]):
            assert abs(100*roc_auc_score(t[mask],sc[mask])-metrics[task][j])<1e-7
    write=R/(d+arm+'.curve.json')
    write.write_text(json.dumps(curve,allow_nan=False))
    return dict(epoch=best['epoch'],epochs=ep,within=within(p,vl,vy,vc,vh),**metrics)
if __name__=='__main__':
    init()
    torch.backends.cuda.matmul.allow_tf32=False
    gate()
    probe=torch.tensor([.5,.5,.5,.5],requires_grad=True)
    matched(probe,[2,2],[(torch.tensor([0]),torch.tensor([1])),([],[])]).backward()
    assert probe.grad[0]<0 and probe.grad[1]>0 and probe.grad[2:].abs().sum()==0
    d=sys.argv[1]
    assert d in ('Logic','Factuality')
    parts,ref=get_data(d)
    assert not set(parts[0][-1])&set(parts[1][-1])
    result=dict(layer=layers[d],read_depth=32,first_depth=layers[d],domain=d,reference=ref)
    for arm in ['linear','recurrent']:
        result[arm]=fit(d,parts,arm,ref)
    result['anchor']=json.loads((R/(d+'.gap.json')).read_text())
    result['verified']=True
    f=R/(d+'.json')
    f.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False));f.with_suffix('.tmp').replace(f)
    print('VERIFIED',d,flush=True)
