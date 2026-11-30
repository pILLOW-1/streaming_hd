"""Live, detached previous-state gates; original position batches and optimizer."""
import os,sys,time,json,hashlib,resource,fcntl,importlib.util,copy
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'a2_original'))
spec=importlib.util.spec_from_file_location('frozen_native',BASE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from model import OrderedHeads,objective
from pooling import pools
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='SimpleStreaming'
m.HERE=HERE;m.ROOT=ROOT

@triton.jit
def causal_gate_dual(Q0,Q1,G0,G1,START,LENGTH,OUT,N:tl.constexpr,B:tl.constexpr):
    trajectory=tl.program_id(0)*B+tl.arange(0,B);valid=trajectory<N
    start=tl.load(START+trajectory,valid,0);length=tl.load(LENGTH+trajectory,valid,0);previous=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t;tl.store(OUT+i,previous,mask)
        q0=tl.load(Q0+i,mask,0);q1=tl.load(Q1+i,mask,0);g0=tl.load(G0+i,mask,0);g1=tl.load(G1+i,mask,0)
        q=previous*q1+(1-previous)*q0;r=previous*g1+(1-previous)*g0;previous=q+(1-q)*r

class Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear');self.continuation=copy.deepcopy(self.conditional_prefix);self.step_in_error=copy.deepcopy(self.step)
    def logp(self,e,c,gate):
        z0=self.step(e).squeeze(1);z1=self.step_in_error(e).squeeze(1);l0=self.conditional_prefix(c).squeeze(1);l1=self.continuation(c).squeeze(1)
        u=gate.log();v=torch.log1p(-gate)
        lq=torch.logaddexp(u+F.logsigmoid(z1),v+F.logsigmoid(z0));lnq=torch.logaddexp(u+F.logsigmoid(-z1),v+F.logsigmoid(-z0))
        lr=torch.logaddexp(u+F.logsigmoid(l1),v+F.logsigmoid(l0));lnr=torch.logaddexp(u+F.logsigmoid(-l1),v+F.logsigmoid(-l0))
        return torch.stack((lq,lnq+lr,lnq+lnr),1)
    @torch.no_grad()
    def gates(self,x):
        e,c,pos,starts,lengths=x
        q0=self.step(e).squeeze(1).sigmoid();q1=self.step_in_error(e).squeeze(1).sigmoid();g0=self.conditional_prefix(c).squeeze(1).sigmoid();g1=self.continuation(c).squeeze(1).sigmoid();out=torch.empty_like(q0)
        causal_gate_dual[(triton.cdiv(len(starts),32),)](q0,q1,g0,g1,starts,lengths,out,len(starts),32,enable_fp_fusion=False)
        return out
    def forward_positions(self,x,batch=None):
        pos=x[2]if batch is None else x[2][batch]
        return self.logp(x[0][pos],x[1][pos],self.gates(x)[pos])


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
        result[part]=(torch.from_numpy(np.concatenate(es)).cuda(),torch.from_numpy(np.concatenate(cs)).cuda(),torch.tensor(positions,device='cuda'),torch.tensor(starts,device='cuda'),torch.tensor(lengths,device='cuda'))
        print('INPUT',domain,part,layer,'supervised',len(d.y),'all_steps',cursor,'trajectories',len(starts),flush=True)
    return data,result,proof

@torch.inference_mode()
def predict(net,x):return net.forward_positions(x).exp().cpu().numpy()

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
    m.setup();torch.manual_seed(42);base=OrderedHeads(5120,'linear').cuda();torch.manual_seed(42);net=Heads().cuda()
    assert torch.equal(base.step.weight,net.step.weight)and torch.equal(base.step.bias,net.step.bias)and torch.equal(net.step.weight,net.step_in_error.weight)and torch.equal(base.conditional_prefix.weight,net.conditional_prefix.weight)
    e=torch.randn(13,5120,device='cuda');c=torch.randn_like(e);pos=torch.arange(13,device='cuda');starts=torch.tensor([0,4,10],device='cuda');lengths=torch.tensor([4,6,3],device='cuda');x=(e,c,pos,starts,lengths)
    assert torch.allclose(base(torch.cat([e,c],1)),net.forward_positions(x),atol=1e-6,rtol=1e-6)
    with torch.no_grad():net.step_in_error.weight.add_(.01);net.continuation.weight.add_(.02)
    actual=net.gates(x);expected=torch.empty_like(actual)
    with torch.no_grad():
        q0=net.step(e).squeeze(1).sigmoid();q1=net.step_in_error(e).squeeze(1).sigmoid();g0=net.conditional_prefix(c).squeeze(1).sigmoid();g1=net.continuation(c).squeeze(1).sigmoid()
        for begin,length in zip(starts.tolist(),lengths.tolist()):
            previous=e.new_zeros(())
            for i in range(begin,begin+length):
                expected[i]=previous;q=previous*q1[i]+(1-previous)*q0[i];r=previous*g1[i]+(1-previous)*g0[i];previous=q+(1-q)*r
    assert not actual.requires_grad and torch.allclose(actual,expected,atol=1e-6,rtol=1e-6)and torch.count_nonzero(actual[starts])==0
    p=net.forward_positions(x).exp();qq=actual*q1+(1-actual)*q0;rr=actual*g1+(1-actual)*g0
    assert torch.allclose(p[:,0],qq,atol=1e-6,rtol=1e-6)and torch.allclose(p[:,:2].sum(1),qq+(1-qq)*rr,atol=1e-6,rtol=1e-6)and torch.allclose(p.sum(1),torch.ones_like(qq),atol=1e-6)
    y=torch.tensor([0,1,0,0,1,0,1,0,0,1,0,0,1],device='cuda');labels=torch.tensor([0,1,1,0,1,1,1,0,1,1,0,1,1],device='cuda');objective(net.forward_positions(x),y,labels,'ce').backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());assert net.step.weight.grad.abs().sum()>0 and net.step_in_error.weight.grad.abs().sum()>0;assert sum(p.numel()for p in net.parameters())==20484
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',initial_control_equivalence=True,Step_heads_copied=True,Step_probability_mixture=True,Prefix_unchanged=True,sequential_recurrence_reference=True,first_gate_zero=True,previous_gate_detached=True,both_Step_branch_gradients_nonzero=True,gradients_finite=True,parameters=20484,worker_SHA256=m.sha(__file__),native_worker_SHA256=m.sha(BASE/'worker.py'),pooling_SHA256=m.sha(BASE/'a2_original/pooling.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))

if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='finalize':finalize(sys.argv[2])
    else:raise ValueError(sys.argv[1])
