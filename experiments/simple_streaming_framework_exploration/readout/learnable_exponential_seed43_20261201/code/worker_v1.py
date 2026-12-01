"""Live, detached previous-state gates; original position batches and optimizer."""
import os,sys,time,json,hashlib,resource,fcntl,importlib.util,copy
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'a2_original'))
spec=importlib.util.spec_from_file_location('frozen_native',BASE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from model import OrderedHeads,objective
from pooling import pools
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='LearnableExponential'
m.HERE=HERE;m.ROOT=ROOT

class ExponentialPools(torch.autograd.Function):
    """Exact weighted sums of frozen tokens; analytic scalar-coefficient derivatives."""
    @staticmethod
    def forward(ctx,tokens,bounds,beta_step,beta_prefix):
        tokens=tokens.float();bounds=bounds.to(tokens.device)
        n=len(tokens);j=torch.arange(n,device=tokens.device,dtype=torch.float32)
        left,end=bounds[:,0],bounds[:,1];length=end-left
        u=(j[None,:]-left[:,None])/torch.clamp(length[:,None]-1,min=1)
        local=(j[None,:]>=left[:,None])&(j[None,:]<end[:,None])
        visible=j[None,:]<end[:,None]
        s=(beta_step*u).masked_fill(~local,-torch.inf)
        # Subtracting a position-dependent constant within a bag leaves softmax unchanged.
        p=(j[None,:]-end[:,None]+1)*beta_prefix
        p=p.masked_fill(~visible,-torch.inf)
        a=s.softmax(1);b=p.softmax(1)
        da=a*(u-(a*u).sum(1,keepdim=True))
        # Center positions before computing the derivative for numerical stability.
        v=j[None,:]-end[:,None]+1
        db=b*(v-(b*v).sum(1,keepdim=True))
        z=torch.cat([a,b,da,db],0)@tokens
        e,c,de,dc=z.chunk(4,0)
        ctx.save_for_backward(de,dc)
        return e,c
    @staticmethod
    def backward(ctx,ge,gc):
        de,dc=ctx.saved_tensors
        return None,None,(ge*de).sum(),(gc*dc).sum()

class Inputs:
    def __init__(self,data,blocks):
        self.data=data;self.rows=[blocks[r['sample_id']]for r in data.records]
        self.lookup=[];self.ids=[];self.banks=[];cursor=0
        for row,raw in zip(data.records,self.rows):
            ids=row['retained_original_step_ids']
            self.lookup.extend((len(self.banks),int(s))for s in ids)
            self.ids.append(np.arange(cursor,cursor+len(ids)));cursor+=len(ids)
            self.banks.append(torch.from_numpy(raw[3].view(np.int16)).view(torch.bfloat16).cuda())
    def pack(self,indices):
        wanted={}
        for ix in indices:
            ri,step=self.lookup[int(ix)];wanted.setdefault(ri,[]).append((int(ix),step))
        packed=[];order=[]
        for ri,items in sorted(wanted.items()):
            bounds=self.rows[ri][4][[s for _,s in items]]
            end=int(bounds[:,1].max())
            packed.append((self.banks[ri][:end],torch.from_numpy(bounds).cuda()))
            order.extend(i for i,_ in items)
        indices=list(map(int,indices));where={v:i for i,v in enumerate(order)}
        return packed,torch.tensor([where[i]for i in indices],device='cuda')

class Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear')
        self.beta_step=nn.Parameter(torch.tensor(3.,dtype=torch.float32))
        self.beta_prefix=nn.Parameter(torch.tensor(.003,dtype=torch.float32))
    def from_packed(self,x):
        packed,order=x;es=[];cs=[]
        for tokens,bounds in packed:
            e,c=ExponentialPools.apply(tokens,bounds,self.beta_step,self.beta_prefix)
            es.append(e);cs.append(c)
        e=torch.cat(es)[order];c=torch.cat(cs)[order]
        return super().forward(torch.cat([e,c],1))
    def forward_positions(self,x,batch=None):
        indices=np.arange(len(x.lookup))if batch is None else batch.detach().cpu().numpy()
        return self.from_packed(x.pack(indices))


def features(domain,parts,layer):
    data={p:m.Dataset(domain,p)for p in parts};wanted={r['sample_id']for d in data.values()for r in d.records};blocks={};proof=[]
    for oldpart in ['train','val','test']:
        old=m.old_data(domain,oldpart);path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy'];assert pin['layer']==layer and path.stat().st_size==pin['bytes'];raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.shape==(old.receipt['tokens'],5120)and raw.dtype==np.dtype('<u2')
        for offset,origin,spans,history,slots,steps in old.history:
            sample=str(old.keys[slots.start]).rsplit(':',1)[0]
            if sample not in wanted:continue
            pool={'step_exp':np.empty((len(spans),0),np.float32),'prefix_exp':np.empty((len(spans),0),np.float32)};tokens=np.array(raw[offset:offset+spans[-1][1]-origin],copy=True);bounds=np.asarray([(a-origin,b-origin)for a,b in spans]);blocks[sample]=(pool['step_exp'],pool['prefix_exp'],steps,tokens,bounds)
        proof.append(dict(old_split=oldpart,source=str(path),bytes=path.stat().st_size,pins=old.pins));raw._mmap.close()
    assert set(blocks)==wanted
    result={p:Inputs(d,blocks)for p,d in data.items()}
    for p,d in data.items():print('INPUT',domain,p,layer,'supervised',len(d.y),'all_steps',sum(len(v[0])for v in result[p].rows),'raw_tokens',sum(len(v[3])for v in result[p].rows),flush=True)
    return data,result,proof

@torch.inference_mode()
def predict(net,x):
    net.eval();out=np.empty((len(x.lookup),3),np.float32)
    for ids in x.ids:out[ids]=net.forward_positions(x,torch.tensor(ids)).exp().cpu().numpy()
    return out


def fit(domain,layer):
    m.setup();out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'DONE.json').exists():return
        data,x,proof=features(domain,['train','val'],layer);train,val=data['train'],data['val'];tx,vx=x['train'],x['val']
        assert not set(train.group)&set(val.group)
        m.save_json(out/'INPUT_PINS.json',dict(split_SHA256=m.sha(HERE/'SPLIT.json'),sources=proof,all_original_steps=True,source_pooling_SHA256=m.sha(BASE/'a2_original/pooling.py')))
        torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':m.sha(__file__),'pooling_design':'learnable_exponential_v1'}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time();net.train()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);loss=objective(net.forward_positions(tx,ix),y[ix],c[ix],'ce');loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());opt.step()
            p=predict(net,vx);stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(arm=ARM,domain=domain,layer=layer,epoch=epoch,metrics=stats)
                m.atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            m.atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=pins))
            m.save_json(out/'RESOURCE_PROFILE.json',dict(runtime_worker_SHA256=m.sha(__file__),time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            print('EPOCH',domain,layer,epoch,'seconds',time.time()-clock,stats,flush=True)
            if epoch-best['epoch']>=10:break
        m.save_json(out/'DONE.json',dict(best,learned_coefficients={'step':float(net.beta_step.detach()),'prefix':float(net.beta_prefix.detach())},trained_epochs=epoch,checkpoint='best.pt',checkpoint_sha256=m.sha(out/'best.pt'),val_prediction_sha256=m.sha(out/'val.npz')))

def finalize(domain):
    m.setup();out=ROOT/domain/ARM;out.mkdir(parents=True,exist_ok=True)
    with (out/'.final.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'TEST_COMPLETE.json').exists():return
        rows=[m.rd(out/f'layer_{l:02d}/DONE.json') for l in range(1,65)]
        selected=dict(max(rows,key=lambda r:m.a2.rank(r['metrics'])));leaf=out/f"layer_{selected['layer']:02d}";selected['path']=str(leaf.relative_to(out)/'best.pt')
        assert m.sha(leaf/'best.pt')==selected['checkpoint_sha256']
        frozen=out/'FROZEN.json'
        if frozen.exists():assert m.rd(frozen)['checkpoint_sha256']==selected['checkpoint_sha256']
        else:m.save_json(frozen,dict(selected,split_sha256=m.sha(HERE/'SPLIT.json')))
        val=m.Dataset(domain,'val')
        with np.load(leaf/'val.npz',allow_pickle=False) as z:
            assert np.array_equal(z['position_id'],val.keys)
            thresholds=[m.stream.select_threshold(y,s) for y,s in zip([val.y,val.c],[z['probability'][:,0],z['probability'][:,:2].sum(1)])]
        m.save_json(out/'VAL_THRESHOLDS.json',dict(thresholds=thresholds,selection=selected))
        # Prepare label-independent inputs before the once-only TEST start marker.
        data,x,proof=features(domain,['test'],selected['layer']);test=data['test'];net=Heads().cuda();net.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True))
        marker=out/'TEST_STARTED.json'
        assert not marker.exists(),'Inspect any saved prediction before retrying interrupted TEST'
        m.save_json(marker,dict(selection=selected,thresholds=thresholds,split_sha256=m.sha(HERE/'SPLIT.json')))
        p=predict(net,x['test']);scores=dict(step=p[:,0],prefix=p[:,:2].sum(1))
        np.savez_compressed(out/'test.npz',position_id=test.keys,y=test.y,c=test.c,group=test.group,prior=test.prior,**scores)
        metrics={level:m.stream.evaluate_metrics(test.y if level=='step' else test.c,s,thresholds[i]) for i,(level,s) in enumerate(scores.items())}
        m.save_json(out/'TEST_COMPLETE.json',dict(domain=domain,arm=ARM,metrics=metrics,selection=selected,thresholds=thresholds,prediction_sha256=m.sha(out/'test.npz'),split_sha256=m.sha(HERE/'SPLIT.json')))
        print('TEST_COMPLETE',domain,metrics,flush=True)

def gate():
    m.setup();max_pool=0.;max_grad=0.;max_native=0.
    for width in [8,5120]:
        torch.manual_seed(42);net=Heads(width).cuda()
        # Include gaps, a one-token step, nonconsecutive supervised steps, and full prefix.
        tokens=torch.randn(31,width,device='cuda')
        bounds=torch.tensor([[0,1],[2,9],[12,19],[24,31]],device='cuda')
        for bs,bp in [(3.,.003),(-2.,-.017),(0.,0.),(4.2,.11)]:
            a=torch.tensor(bs,device='cuda',requires_grad=True);b=torch.tensor(bp,device='cuda',requires_grad=True)
            e,c=ExponentialPools.apply(tokens,bounds,a,b)
            es=[];cs=[]
            for left,end in bounds.tolist():
                bag=tokens[left:end];u=torch.linspace(0,1,len(bag),device='cuda')
                es.append(((a*u).softmax(0)[:,None]*bag).sum(0))
                v=torch.arange(end,device='cuda',dtype=torch.float32)
                cs.append(((b*v).softmax(0)[:,None]*tokens[:end]).sum(0))
            er,cr=torch.stack(es),torch.stack(cs)
            max_pool=max(max_pool,float((e-er).abs().max()),float((c-cr).abs().max()))
            assert torch.allclose(e,er,atol=3e-6,rtol=3e-5)
            assert torch.allclose(c,cr,atol=3e-6,rtol=3e-5)
            ge=torch.randn_like(e);gc=torch.randn_like(c)
            actual=torch.autograd.grad((e*ge).sum()+(c*gc).sum(),(a,b),retain_graph=True)
            reference=torch.autograd.grad((er*ge).sum()+(cr*gc).sum(),(a,b))
            for v,w in zip(actual,reference):
                max_grad=max(max_grad,float((v-w).abs()));assert torch.allclose(v,w,atol=.003,rtol=3e-4),(v,w)
        # Validate initialization against native pooling, allowing FP32/FP64 reduction differences.
        spans=[tuple(x)for x in bounds.tolist()]
        native=pools(tokens.cpu().numpy(),spans,0,('step_exp','prefix_exp'))
        e,c=ExponentialPools.apply(tokens,bounds,net.beta_step,net.beta_prefix)
        for name,v in [('step_exp',e),('prefix_exp',c)]:
            ref=torch.from_numpy(native[name]).cuda();max_native=max(max_native,float((v-ref).abs().max()))
            assert torch.allclose(v,ref,atol=3e-6,rtol=3e-5)
        lp=net.from_packed(([(tokens,bounds)],torch.arange(4,device='cuda')))
        objective(lp,torch.tensor([1,0,0,1],device='cuda'),torch.tensor([1,1,0,1],device='cuda'),'ce').backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all()for v in net.parameters())
        assert abs(float(net.beta_step.grad))>0 and abs(float(net.beta_prefix.grad))>0
        assert sum(v.numel()for v in net.parameters())==2*width+4
        altered=tokens.clone();altered[19:]+=100
        e0,c0=ExponentialPools.apply(tokens,bounds[:3],net.beta_step,net.beta_prefix)
        e1,c1=ExponentialPools.apply(altered,bounds[:3],net.beta_step,net.beta_prefix)
        assert torch.equal(e0,e1)and torch.equal(c0,c1),'future tokens leaked'
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',parameters=10244,learnable_scalars=2,initialization=[3.,.003],parameterization='direct unconstrained',coefficient_gradients_match_reference=True,negative_and_zero_coefficients_valid=True,native_pool_max_abs_error=max_native,pool_max_abs_error=max_pool,gradient_max_abs_error=max_grad,causality=True,all_original_visible_tokens=True,worker_SHA256=m.sha(__file__),native_worker_SHA256=m.sha(BASE/'worker.py'),pooling_SHA256=m.sha(BASE/'a2_original/pooling.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))

if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='finalize':finalize(sys.argv[2])
    else:raise ValueError(sys.argv[1])
