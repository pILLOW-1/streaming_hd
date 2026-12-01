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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='BoundedMaxPrefix'
m.HERE=HERE;m.ROOT=ROOT

class Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear')
        if ARM=='BoundedMaxPrefix':
            original=self.conditional_prefix
            self.conditional_prefix=nn.Linear(width+1,1)
            with torch.no_grad():
                self.conditional_prefix.weight[:,:width].copy_(original.weight)
                self.conditional_prefix.weight[:,width:].zero_()
                self.conditional_prefix.bias.copy_(original.bias)
        elif ARM=='RelativeStepW3':
            original=self.step
            self.step=nn.Linear(width*2,1)
            with torch.no_grad():
                self.step.weight[:,:width].copy_(original.weight)
                self.step.weight[:,width:].zero_()
                self.step.bias.copy_(original.bias)
        else:raise ValueError(ARM)
    def forward_positions(self,x,batch=None):
        e,c,pos,starts,lengths,relative,padded_index,padded_valid=x
        pos=pos if batch is None else pos[batch]
        if ARM=='BoundedMaxPrefix':
            # Differentiable inclusive maximum, reset for every original trajectory.
            all_z=self.step(e).squeeze(1)
            padded=all_z.sigmoid()[padded_index].masked_fill(~padded_valid,0)
            maxima=torch.cummax(padded,dim=1).values[padded_valid]
            z=all_z[pos]
            h=torch.cat((e[pos],maxima[pos,None]),1)
        else:
            z=self.step(torch.cat((e[pos],relative[pos]),1)).squeeze(1)
            h=c[pos]
        conditional=self.conditional_prefix(h).squeeze(1)
        return torch.stack((F.logsigmoid(z),F.logsigmoid(-z)+F.logsigmoid(conditional),F.logsigmoid(-z)+F.logsigmoid(-conditional)),1)

def enrich(x):
    e,c,pos,starts,lengths=x
    n=len(e);index=torch.arange(n,device=e.device)
    trajectory_start=torch.repeat_interleave(starts,lengths)
    previous=torch.zeros_like(e)
    for lag in (1,2,3):
        valid=index-lag>=trajectory_start
        previous[valid]+=e[index[valid]-lag]
    relative=e-previous/3
    offset=torch.arange(int(lengths.max()),device=e.device)
    valid=offset[None,:]<lengths[:,None]
    padded=(starts[:,None]+offset[None,:]).clamp_max(n-1)
    return (*x,relative,padded,valid)

def features(domain,parts,layer):
    data={p:m.Dataset(domain,p) for p in parts};wanted={r['sample_id'] for d in data.values() for r in d.records}
    blocks={};proof=[]
    for oldpart in ['train','val','test']:
        old=m.old_data(domain,oldpart)
        path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy']
        assert pin['layer']==layer and path.stat().st_size==pin['bytes']
        raw=np.load(path,mmap_mode='r',allow_pickle=False)
        assert raw.shape==(old.receipt['tokens'],5120) and raw.dtype==np.dtype('<u2')
        for offset,origin,spans,history,slots,steps in old.history:
            sample=str(old.keys[slots.start]).rsplit(':',1)[0]
            if sample not in wanted:continue
            visible=(raw[offset:offset+spans[-1][1]-origin].astype(np.uint32)<<16).view(np.float32)
            assert np.isfinite(visible).all()
            pool=pools(visible,spans,origin,('step_exp','prefix_exp'))
            # Preserve the control's exact retained-endpoint FP32 rounding as
            # well as its mathematical readout. Missing intermediate endpoints
            # are additionally evaluated only for causal state propagation.
            retained=pools(visible,[spans[i] for i in steps],origin,('prefix_exp',))['prefix_exp']
            pool['prefix_exp'][steps]=retained
            blocks[sample]=(pool['step_exp'],pool['prefix_exp'],steps)
        proof.append(dict(old_split=oldpart,source=str(path),bytes=path.stat().st_size,pins=old.pins))
        raw._mmap.close()
    assert set(blocks)==wanted
    result={}
    for part,d in data.items():
        es=[];cs=[];positions=[];starts=[];lengths=[];cursor=0
        for row in d.records:
            e,c,steps=blocks[row['sample_id']]
            assert steps==row['retained_original_step_ids']
            starts.append(cursor);lengths.append(len(e));positions.extend((np.asarray(steps)+cursor).tolist())
            es.append(e);cs.append(c);cursor+=len(e)
        result[part]=enrich((torch.from_numpy(np.concatenate(es)).cuda(),torch.from_numpy(np.concatenate(cs)).cuda(),torch.tensor(positions,device='cuda'),torch.tensor(starts,device='cuda'),torch.tensor(lengths,device='cuda')))
        print('INPUT',domain,part,layer,'supervised',len(d.y),'all_steps',cursor,'trajectories',len(starts),flush=True)
    return data,result,proof

@torch.inference_mode()
def predict(net,x):return net.forward_positions(x).exp().cpu().numpy()

def fit(domain,layer,loaded=None):
    m.setup();out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'DONE.json').exists():return
        data,x,proof=loaded if loaded is not None else features(domain,['train','val'],layer);train,val=data['train'],data['val'];tx,vx=x['train'],x['val']
        assert not set(train.group)&set(val.group)
        m.save_json(out/'INPUT_PINS.json',dict(split_SHA256=m.sha(HERE/'SPLIT.json'),sources=proof,all_original_steps=True,source_pooling_SHA256=m.sha(BASE/'a2_original/pooling.py')))
        torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':m.sha(__file__)}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);loss=objective(net.forward_positions(tx,ix),y[ix],c[ix],'ce');loss.backward();opt.step()
            p=predict(net,vx);stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(arm=ARM,domain=domain,layer=layer,epoch=epoch,metrics=stats)
                m.atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            m.atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=pins))
            m.save_json(out/'RESOURCE_PROFILE.json',dict(time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            print('EPOCH',domain,layer,epoch,'seconds',time.time()-clock,stats,flush=True)
            if epoch-best['epoch']>=10:break
        m.save_json(out/'DONE.json',dict(best,trained_epochs=epoch,checkpoint='best.pt',checkpoint_sha256=m.sha(out/'best.pt'),val_prediction_sha256=m.sha(out/'val.npz')))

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
    global ARM
    m.setup();proof=[]
    for arm in ['BoundedMaxPrefix','RelativeStepW3']:
        ARM=arm;torch.manual_seed(42);base=OrderedHeads(5120,'linear').cuda();torch.manual_seed(42);net=Heads().cuda()
        e=torch.randn(13,5120,device='cuda');c=torch.randn_like(e);pos=torch.arange(13,device='cuda');starts=torch.tensor([0,4,10],device='cuda');lengths=torch.tensor([4,6,3],device='cuda');x=enrich((e,c,pos,starts,lengths))
        assert torch.equal(net.step.weight[:,:5120],base.step.weight)
        assert torch.equal(net.conditional_prefix.weight[:,:5120],base.conditional_prefix.weight)
        for start,length in zip(starts.tolist(),lengths.tolist()):
            for t in range(start,start+length):
                expected=e[t]-sum([e[i] for i in range(max(start,t-3),t)],torch.zeros_like(e[t]))/3
                assert torch.allclose(x[5][t],expected,atol=1e-6,rtol=1e-6)
        if arm=='RelativeStepW3':
            assert torch.allclose(base(torch.cat([e,c],1)),net.forward_positions(x),atol=1e-6,rtol=1e-6)
        else:
            with torch.no_grad():net.conditional_prefix.weight[:,-1]=.75
            q=net.step(e).squeeze(1).sigmoid();expected=torch.cat([torch.cummax(q[s:s+n],0).values for s,n in zip(starts.tolist(),lengths.tolist())])
            padded=q[x[6]].masked_fill(~x[7],0);actual=torch.cummax(padded,1).values[x[7]]
            assert torch.equal(actual,expected) and torch.equal(actual[starts],q[starts])
            # Prefix loss can reach the historical q that wins the maximum.
            actual[-1].backward(retain_graph=True);assert net.step.weight.grad is not None
            net.zero_grad(set_to_none=True)
        lp=net.forward_positions(x);assert torch.allclose(lp.exp().sum(1),torch.ones(13,device='cuda'),atol=1e-6)
        objective(lp,torch.tensor([0,1,0,0,1,0,1,0,0,1,0,0,1],device='cuda'),torch.ones(13,device='cuda',dtype=torch.long),'ce').backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        proof.append(dict(arm=arm,parameters=sum(p.numel() for p in net.parameters()),gate='PASS'))
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',arms=proof,trajectory_reset=True,relative_window=3,relative_denominator=3,zero_padded_history=True,inclusive_max=True,max_gradient_detached=False,worker_SHA256=m.sha(__file__),native_worker_SHA256=m.sha(BASE/'worker.py'),pooling_SHA256=m.sha(BASE/'a2_original/pooling.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':
        domain,layer=sys.argv[2],int(sys.argv[3]);loaded=features(domain,['train','val'],layer)
        for arm in ['BoundedMaxPrefix','RelativeStepW3']:
            ARM=arm;fit(domain,layer,loaded)
        m.save_json(ROOT/domain/f'layer_{layer:02d}'/'DONE.json',dict(domain=domain,layer=layer,arms=['BoundedMaxPrefix','RelativeStepW3']))
    elif action=='finalize':
        ARM=sys.argv[3];finalize(sys.argv[2])
    else:raise ValueError(action)
