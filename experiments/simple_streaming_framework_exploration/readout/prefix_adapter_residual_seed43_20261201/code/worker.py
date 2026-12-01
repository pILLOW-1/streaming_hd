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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='PrefixAdapterOnly'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/prefix_adapter_residual_seed43_20261201')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

from reader import AdapterReadout,optimizer
ARMS=['PrefixAdapterOnly','PrefixAdapterResidual']

class Inputs:
    def __init__(self,data,blocks):
        self.data=data;self.rows=[blocks[r['sample_id']]for r in data.records];self.lookup=[];self.ids=[];self.offsets=[];bags=[];cursor=0;offset=0
        for ri,(row,raw)in enumerate(zip(data.records,self.rows)):
            ids=row['retained_original_step_ids'];self.lookup.extend((ri,int(s))for s in ids);self.ids.append(np.arange(cursor,cursor+len(ids)));cursor+=len(ids);self.offsets.append(offset);bags.append(raw[3]);offset+=len(raw[3])
        raw=np.concatenate(bags);self.bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda()
    def pack(self,indices):
        indices=list(map(int,indices));wanted={}
        for ix in indices:
            ri,step=self.lookup[ix];wanted.setdefault(ri,[]).append((ix,step))
        tokens=[];ranges=[];token_queries=[];order=[];cursor=0;queries=0
        for ri,items in sorted(wanted.items()):
            bounds=self.rows[ri][4];offset=self.offsets[ri];last=max(s for _,s in items);end=int(bounds[last,1]);first_query=queries
            tokens.append(np.arange(offset,offset+end,dtype=np.int64))
            for ix,step in items:
                lo,hi=map(int,bounds[step]);ranges.extend([(cursor+lo,cursor+hi,0),(cursor,cursor+hi,1)]);queries+=2;order.append(ix)
            token_queries.append(np.tile(np.asarray([[first_query,queries]],np.int64),(end,1)));cursor+=end
        positions={v:i for i,v in enumerate(order)};gpu=lambda x:torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.int64)
        return self.bank,gpu(np.concatenate(tokens)),gpu(ranges),gpu(np.concatenate(token_queries)),gpu([positions[i]for i in indices])

class Heads(AdapterReadout):
    def __init__(self,width=5120):super().__init__(OrderedHeads(width,'linear'),ARM=='PrefixAdapterResidual',width,64)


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
    rvalues=np.empty(len(x.lookup),np.float32)
    for first in range(0,len(x.lookup),256):
        ids=torch.arange(first,min(first+256,len(x.lookup)),device='cuda');out[first:first+len(ids)]=net.forward_positions(x,ids).exp().cpu().numpy();rvalues[first:first+len(ids)]=net.last_r.cpu().numpy()
    net.last_prediction_r=rvalues
    return out


def fit(domain,layer,loaded=None):
    m.setup();out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'DONE.json').exists():return
        data,x,proof=loaded if loaded is not None else features(domain,['train','val'],layer);train,val=data['train'],data['val'];tx,vx=x['train'],x['val']
        assert not set(train.group)&set(val.group)
        m.save_json(out/'INPUT_PINS.json',dict(split_SHA256=m.sha(HERE/'SPLIT.json'),sources=proof,all_original_steps=True,source_pooling_SHA256=m.sha(BASE/'a2_original/pooling.py')))
        torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=optimizer(net)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'prefix_only_adapter_or_residual_fixed_Step_pool','arm':ARM,'reader_SHA256':m.sha(HERE/'reader.py')}]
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
            m.save_json(out/'RESOURCE_PROFILE.json',dict(runtime_worker_SHA256=RUNTIME_WORKER_SHA256,time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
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
def fit_pair(domain,layer):
    global ARM
    loaded=features(domain,['train','val'],layer)
    for arm in ARMS:
        ARM=arm;fit(domain,layer,loaded)
    out=ROOT/domain/'PAIR'/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
    m.save_json(out/'DONE.json',dict(domain=domain,layer=layer,arms=ARMS,runtime_worker_SHA256=RUNTIME_WORKER_SHA256))

def gate():
    global ARM
    from types import SimpleNamespace
    m.setup();proof=[]
    for width in [8,5120]:
        for arm in ARMS:
            ARM=arm;torch.manual_seed(42);original=OrderedHeads(width,'linear').cuda();torch.manual_seed(42);net=Heads(width).cuda()
            assert not hasattr(net,'query_step')
            for k,v in original.state_dict().items():assert torch.equal(v,net.state_dict()[k]),k
            raw=torch.randn(51,width).bfloat16().view(torch.int16).cpu().numpy().view(np.uint16);data=SimpleNamespace(records=[{'sample_id':'A','retained_original_step_ids':[0,2]},{'sample_id':'B','retained_original_step_ids':[1]}]);blocks={'A':(None,None,None,raw[:19],np.array([[0,4],[5,10],[11,19]])),'B':(None,None,None,raw[19:],np.array([[0,7],[8,19],[20,32]]))};x=Inputs(data,blocks);packed=x.pack([2,0,1]);y=torch.tensor([0,1,0],device='cuda');c=torch.tensor([1,1,0],device='cuda')
            for initialized in [True,False]:
                if not initialized:
                    with torch.no_grad():
                        net.up.weight.normal_(0,.02);net.query_prefix.normal_(0,.01)
                        if net.residual:net.residual_weight.normal_(0,.01)
                other=copy.deepcopy(net);net.zero_grad(set_to_none=True);other.zero_grad(set_to_none=True);out=net.from_packed(packed);ref=other.from_packed(packed,True);torch.testing.assert_close(out,ref,rtol=3e-4,atol=2e-5);objective(out,y,c,'ce').backward();objective(ref,y,c,'ce').backward();maxerr=0.
                for (name,p),(othername,q)in zip(net.named_parameters(),other.named_parameters()):
                    assert name==othername and p.grad is not None and q.grad is not None and torch.isfinite(p.grad).all();torch.testing.assert_close(p.grad,q.grad,rtol=3e-3,atol=2e-5);maxerr=max(maxerr,float((p.grad-q.grad).abs().max()))
                if initialized:
                    bank,index,ranges,tq,order=packed;h=bank[index].float();pools=[]
                    for begin,end,head in ranges.tolist():
                        fixed=3*torch.linspace(0,1,end-begin,device='cuda')if head==0 else .003*torch.arange(1-(end-begin),1,device='cuda');pools.append((fixed.softmax(0)[:,None]*h[begin:end]).sum(0))
                    es=torch.stack(pools[0::2])[order];cs=torch.stack(pools[1::2])[order];torch.testing.assert_close(out,original(torch.cat([es,cs],1)),rtol=3e-4,atol=2e-5)
                net.zero_grad(set_to_none=True);(-net.from_packed(packed)[:,0].mean()).backward()
                for name,p in net.named_parameters():
                    if name.startswith(('down.','up.','query_prefix','residual_weight')):assert p.grad is None or torch.count_nonzero(p.grad)==0,name
                before=net.from_packed(packed)[:,0].detach().clone()
                with torch.no_grad():
                    net.up.weight.add_(.01);net.query_prefix.add_(.01)
                    if net.residual:net.residual_weight.add_(.01)
                assert torch.equal(before,net.from_packed(packed)[:,0]),'Step changes through Prefix adaptation'
                proof.append(dict(width=width,arm=arm,initialized=initialized,parameters=sum(p.numel()for p in net.parameters()),max_logprob_error=float((out-ref).abs().max()),max_all_parameter_gradient_error=maxerr,N_only_adapter_gradients_zero=True,Step_invariant_to_adapter_query_changes=True))
                if initialized:
                    with torch.no_grad():
                        net.up.weight.zero_();net.query_prefix.zero_()
                        if net.residual:net.residual_weight.zero_()
            before=net.from_packed(packed).detach().clone();unused=[i for i in range(len(x.bank))if i not in set(packed[1].cpu().tolist())]
            if unused:
                with torch.no_grad():x.bank[unused]=100
                assert torch.equal(before,net.from_packed(packed))
            opt=optimizer(net);groups=[dict(weight_decay=g['weight_decay'],parameters=sum(p.numel()for p in g['params']))for g in opt.param_groups]
            assert [g['weight_decay']for g in opt.param_groups]==([.0001,.001]if net.residual else[.0001])
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=RUNTIME_READER_SHA256,split_SHA256=m.sha(HERE/'SPLIT.json'),proof=proof,common_initial_heads_bitwise_matched=True,initial_Simple_outputs_verified=True,optimized_reference_all_parameter_gradients_verified=True,Step_bypasses_adapter_and_content_query=True,Prefix_only_adapter_supervision=True,causal_prefix_and_excluded_step_geometry=True,TEST_model_replayed=False))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit_pair(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':ARM=sys.argv[3];finalize(sys.argv[2])
    else:raise ValueError(action)
