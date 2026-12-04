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
HERE=Path(__file__).resolve().parent;ROOT=Path('/workspace/qwen_relation/results/science_hami_trajectory_batch_seed43_20261204');ARM='HaMIStepPreviousStateTrajectoryBatch'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/science_hami_trajectory_batch_seed43_20261204')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader_host.py').read_bytes()).hexdigest()

from reader_host import Inputs,Heads
from trajectory_sampler import epoch_positions

def full_prefix(domain,data,e,c,pos,starts,layer):
    full=torch.empty_like(e);full[pos]=c;needed={};cursor=0;proof=[]
    for row in data.records:
        ids=row['retained_original_step_ids'];first=int(starts[int(pos[cursor])]);missing=sorted(set(range(max(ids)+1))-set(ids));cursor+=len(ids)
        if missing:needed[row['sample_id']]=(first,missing)
    if not needed:return full,proof
    for part in ['train','val','test']:
        old=m.old_data(domain,part);wanted=[]
        for offset,origin,spans,history,slots,steps in old.history:
            sample=str(old.keys[slots.start]).rsplit(':',1)[0]
            if sample in needed:wanted.append((sample,offset,origin,spans))
        if not wanted:continue
        name=f'layer_{layer:02d}/reasoning_answer.bf16.npy';path=old.root/name;pin=old.receipt['files'][name];assert path.stat().st_size==pin['bytes']
        raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2')and raw.shape==(old.receipt['tokens'],5120)
        for sample,offset,origin,spans in wanted:
            first,missing=needed.pop(sample);last=max(missing);visible=(raw[offset:offset+spans[last][1]-origin].astype(np.uint32)<<16).view(np.float32)
            assert np.isfinite(visible).all();pooled=pools(visible,spans[:last+1],origin,('prefix_exp',))['prefix_exp']
            full[torch.tensor([first+i for i in missing])]=torch.from_numpy(pooled[missing]);proof.append(dict(original_split=part,source=str(path),source_receipt_pins=old.pins,source_bytes=pin['bytes'],gap_steps=len(missing),visible_SHA256=hashlib.sha256(visible.tobytes()).hexdigest()))
        raw._mmap.close()
    assert not needed
    return full,proof


def features(domain,parts,layer):
    assert domain=='Science'
    from science_inputs import build
    data={p:m.Dataset(domain,p) for p in parts};result={};proof=[]
    for part,d in data.items():
        result[part],pins=build(d,layer,pools,HERE)
        proof.append(pins)
    return data,result,proof

@torch.inference_mode()
def predict(net,x):
    # Fixed weights: each original Step and causal state is evaluated once.
    from reader_host import causal_gate
    import triton
    net.eval();positions=list(range(len(x.bounds)))
    a,b=net.eval_scores(x,positions);q=a.exp()
    context=x.get_prefix(positions)
    l0=net.conditional_prefix(context).flatten();l1=net.continuation(context).flatten()
    del context
    g0=l0.sigmoid();g1=l1.sigmoid();previous=torch.empty_like(q)
    integer=lambda v:torch.as_tensor(v,device=q.device,dtype=torch.int64)
    starts=integer([s for s,n in x.trajectories]);lengths=integer([n for s,n in x.trajectories])
    causal_gate[(triton.cdiv(len(x.trajectories),32),)](q,g0,g1,starts,lengths,previous,len(x.trajectories),32,enable_fp_fusion=False)
    u=previous.log();v=torch.log1p(-previous)
    lr=torch.logaddexp(u+F.logsigmoid(l1),v+F.logsigmoid(l0))
    ln=torch.logaddexp(u+F.logsigmoid(-l1),v+F.logsigmoid(-l0))
    lookup=integer(x.lookup)
    output=torch.stack((a,b+lr,b+ln),1)[lookup].exp().cpu().numpy()
    net.last_prediction_r=lr[lookup].exp().cpu().numpy()
    return output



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
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'HaMI256_BN_ReLU_dropout03_top10pct_plus1_detached_previous_state','reader_SHA256':m.sha(HERE/'reader_host.py'),'input_adapter_SHA256':m.sha(HERE/'science_inputs.py'),'sampler_SHA256':m.sha(HERE/'trajectory_sampler.py')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False)
            if saved['pins']!=pins:
                migration=m.rd(HERE/'IO_EQUIVALENT_RESUME.json');before=copy.deepcopy(saved['pins'])
                assert migration['new_worker_SHA256']==RUNTIME_WORKER_SHA256
                assert migration['new_input_adapter_SHA256']==m.sha(HERE/'science_inputs.py')
                assert before[-1]['worker_SHA256'] in migration['old_worker_SHA256']
                assert before[-1]['input_adapter_SHA256'] in migration['old_input_adapter_SHA256']
                before[-1]['worker_SHA256']=RUNTIME_WORKER_SHA256
                before[-1]['input_adapter_SHA256']=migration['new_input_adapter_SHA256']
                assert before[-1]['reader_SHA256'] in migration['old_reader_SHA256']
                before[-1]['reader_SHA256']=migration['new_reader_SHA256']
                assert before==pins
                m.save_json(out/'IO_EQUIVALENT_RESUME.json',dict(migration,all_other_pins_equal=True,full_optimizer_BN_RNG_preserved=True,previous_epoch=saved['epoch']))
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        profiled=False
        for epoch in range(start,101):
            clock=time.time();net.train();certificate_totals=dict(targets=0,certified=0,full_history_fallback=0,suffix_scored_steps=0,batches=0)
            for cpu_ix in epoch_positions(train.records,rng).split(256):
                diagnostic=(not profiled);wrapped=[];timings={}
                if diagnostic:
                    import cProfile,pstats,io
                    def instrument(obj,name):
                        original=getattr(obj,name)
                        def measured(*args,**kwargs):
                            torch.cuda.synchronize();t0=time.perf_counter();answer=original(*args,**kwargs);torch.cuda.synchronize()
                            v=timings.setdefault(name,dict(calls=0,seconds=0.));v['calls']+=1;v['seconds']+=time.perf_counter()-t0
                            return answer
                        setattr(obj,name,measured);wrapped.append((obj,name,original))
                    for obj,name in [(tx,'histories'),(tx,'tokens'),(tx,'get_prefix'),(net,'step'),(net,'eval_scores'),(net,'rollout'),(net,'forward_positions')]:instrument(obj,name)
                    cpu_profile=cProfile.Profile();cpu_profile.enable()
                ix=cpu_ix.cuda();opt.zero_grad(set_to_none=True);loss=objective(net.forward_positions(tx,cpu_ix),y[ix],c[ix],'ce');loss.backward();assert all(p.grad is not None for p in net.parameters());assert torch.stack([torch.isfinite(p.grad).all() for p in net.parameters()]).all();opt.step()
                if getattr(net,'last_certificate',None):
                    for key in ['targets','certified','full_history_fallback','suffix_scored_steps']:certificate_totals[key]+=net.last_certificate[key]
                    certificate_totals['batches']+=1
                if diagnostic:
                    torch.cuda.synchronize();cpu_profile.disable()
                    for obj,name,original in wrapped:setattr(obj,name,original)
                    stream=io.StringIO();pstats.Stats(cpu_profile,stream=stream).sort_stats('cumulative').print_stats(25)
                    m.save_json(out/'ONE_NORMAL_UPDATE_PROFILE.json',dict(timings=timings,CPU_functions=stream.getvalue(),normal_training_update_only=True,no_model_replay=True));profiled=True
            torch.cuda.synchronize();train_seconds=time.time()-clock
            m.save_json(out/'PHASE_PROGRESS.json',dict(epoch=epoch,phase='VAL',train_seconds=train_seconds,time=time.time()))
            val_clock=time.time();p=predict(net,vx);torch.cuda.synchronize();val_seconds=time.time()-val_clock;stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(arm=ARM,domain=domain,layer=layer,epoch=epoch,metrics=stats)
                m.atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            m.atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=pins))
            m.save_json(out/'RESOURCE_PROFILE.json',dict(runtime_worker_SHA256=RUNTIME_WORKER_SHA256,runtime_reader_SHA256=RUNTIME_READER_SHA256,time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,certificate=certificate_totals,train_seconds=train_seconds,val_seconds=val_seconds,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),execution_mode=getattr(tx,'execution_mode','legacy'),gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            print('EPOCH',domain,layer,epoch,'seconds',time.time()-clock,stats,flush=True)
            if epoch-best['epoch']>=10:break
        m.save_json(out/'DONE.json',dict(best,runtime_worker_SHA256=RUNTIME_WORKER_SHA256,trained_epochs=epoch,checkpoint='best.pt',checkpoint_sha256=m.sha(out/'best.pt'),val_prediction_sha256=m.sha(out/'val.npz')))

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
        np.savez_compressed(out/'test.npz',position_id=test.keys,y=test.y,c=test.c,group=test.group,prior=test.prior,conditional_history=net.last_prediction_r,**scores)
        metrics={level:m.stream.evaluate_metrics(test.y if level=='step' else test.c,s,thresholds[i]) for i,(level,s) in enumerate(scores.items())}
        m.save_json(out/'TEST_COMPLETE.json',dict(domain=domain,arm=ARM,metrics=metrics,selection=selected,thresholds=thresholds,prediction_sha256=m.sha(out/'test.npz'),split_sha256=m.sha(HERE/'SPLIT.json')))
        print('TEST_COMPLETE',domain,metrics,flush=True)
def gate():
    m.setup();net=Heads(8).cuda();net.eval();torch.manual_seed(13)
    tokens=torch.randn(23,8,device='cuda');lengths=[3,4,5,6,5];c=torch.randn(5,8,device='cuda');a,b=net.step(tokens,lengths)
    q=torch.stack([v.sigmoid().topk(int(.1*len(v))+1).values.mean()for v in net.scorer(tokens).flatten().split(lengths)])
    torch.testing.assert_close(a.exp(),q,atol=2e-7,rtol=2e-6)
    from reader_host import causal_gate
    starts=torch.tensor([0,3],device='cuda');lens=torch.tensor([3,2],device='cuda');out=torch.empty_like(q)
    with torch.no_grad():
        net.continuation.weight.add_(.13);g0=net.conditional_prefix(c).flatten().sigmoid();g1=net.continuation(c).flatten().sigmoid()
        causal_gate[(1,)](q,g0,g1,starts,lens,out,2,32,enable_fp_fusion=False)
        ref=[]
        for first,n in [(0,3),(3,2)]:
            previous=q.new_zeros(())
            for i in range(first,first+n):
                ref.append(previous);previous=q[i]+(1-q[i])*(previous*g1[i]+(1-previous)*g0[i])
        ref=torch.stack(ref);torch.testing.assert_close(out,ref,atol=2e-7,rtol=2e-6)
    lp=net.logp(a,b,c,out.detach());r=ref*g1+(1-ref)*g0;expected=torch.stack((q,(1-q)*r,(1-q)*(1-r)),1)
    torch.testing.assert_close(lp.exp(),expected,atol=2e-7,rtol=2e-6)
    objective(lp,torch.tensor([0,1,0,0,0],device='cuda'),torch.tensor([0,1,1,0,1],device='cuda'),'ce').backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all()for v in net.parameters());assert not out.requires_grad
    import hami_reference
    reference=hami_reference.HaMI(8,256).cuda();reference.net[:-1].load_state_dict(net.scorer.state_dict());reference.eval()
    torch.testing.assert_close(net.scorer(tokens).flatten().sigmoid(),reference.net(tokens).flatten(),rtol=0,atol=0)
    torch.manual_seed(103);net.train();actual=net.scorer(tokens).flatten().sigmoid();torch.manual_seed(103);reference.train();expected=reference.net(tokens).flatten();assert torch.equal(actual,expected)
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=RUNTIME_READER_SHA256,split_SHA256=m.sha(HERE/'SPLIT.json'),topk_reference=True,ordered_states=True,finite_gradients=True,causal_recurrence_reference=True,trajectory_reset=True,history_detached=True,history_eval_BN_dropout=True,TEST_model_replayed=False))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':finalize(sys.argv[2])
    else:raise ValueError(action)
