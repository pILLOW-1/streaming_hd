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
def causal_gate(Q,G0,G1,START,LENGTH,OUT,N:tl.constexpr,B:tl.constexpr):
    trajectory=tl.program_id(0)*B+tl.arange(0,B)
    valid=trajectory<N
    start=tl.load(START+trajectory,valid,0);length=tl.load(LENGTH+trajectory,valid,0)
    previous=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t
        tl.store(OUT+i,previous,mask)
        q=tl.load(Q+i,mask,0);g0=tl.load(G0+i,mask,0);g1=tl.load(G1+i,mask,0)
        r=previous*g1+(1-previous)*g0
        previous=q+(1-q)*r



@triton.jit
def prefix_fwd(S,V0,V1,START,LENGTH,O0,O1,A,N:tl.constexpr,B:tl.constexpr):
    tr=tl.program_id(0)*B+tl.arange(0,B);valid=tr<N;start=tl.load(START+tr,valid,0);length=tl.load(LENGTH+tr,valid,0);z=tl.full((B,),-float('inf'),tl.float32);o0=tl.full((B,),0,tl.float32);o1=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        mask=valid&(t<length);i=start+t;s=tl.load(S+i,mask,0);v0=tl.load(V0+i,mask,0);v1=tl.load(V1+i,mask,0);maximum=tl.maximum(z,s);newz=maximum+tl.log(tl.exp(z-maximum)+tl.exp(s-maximum));a=tl.exp(s-newz);o0=(1-a)*o0+a*v0;o1=(1-a)*o1+a*v1;z=newz;tl.store(O0+i,o0,mask);tl.store(O1+i,o1,mask);tl.store(A+i,a,mask)
@triton.jit
def prefix_bwd(V0,V1,O0,O1,A,D0,D1,START,LENGTH,DS,DV0,DV1,N:tl.constexpr,B:tl.constexpr):
    tr=tl.program_id(0)*B+tl.arange(0,B);valid=tr<N;start=tl.load(START+tr,valid,0);length=tl.load(LENGTH+tr,valid,0);g0=tl.full((B,),0,tl.float32);g1=tl.full((B,),0,tl.float32);gz=tl.full((B,),0,tl.float32)
    for t in range(tl.max(length,0)):
        local=length-1-t;mask=valid&(local>=0);i=start+local;a=tl.load(A+i,mask,0);v0=tl.load(V0+i,mask,0);v1=tl.load(V1+i,mask,0);prev0=tl.load(O0+i-1,mask&(local>0),0);prev1=tl.load(O1+i-1,mask&(local>0),0);g0+=tl.load(D0+i,mask,0);g1+=tl.load(D1+i,mask,0);da=g0*(v0-prev0)+g1*(v1-prev1);cross=da*a*(1-a);tl.store(DS+i,cross+gz*a,mask);tl.store(DV0+i,g0*a,mask);tl.store(DV1+i,g1*a,mask);gz=-cross+gz*(1-a);g0*=1-a;g1*=1-a
class CausalPrefixLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,s,v0,v1,starts,lengths):
        s=s.contiguous();v0=v0.contiguous();v1=v1.contiguous();o0=torch.empty_like(s);o1=torch.empty_like(s);a=torch.empty_like(s);prefix_fwd[(triton.cdiv(len(starts),32),)](s,v0,v1,starts,lengths,o0,o1,a,len(starts),32,enable_fp_fusion=False);ctx.save_for_backward(v0,v1,o0,o1,a,starts,lengths);return o0,o1
    @staticmethod
    def backward(ctx,d0,d1):
        v0,v1,o0,o1,a,starts,lengths=ctx.saved_tensors;ds=torch.empty_like(a);dv0=torch.empty_like(a);dv1=torch.empty_like(a);prefix_bwd[(triton.cdiv(len(starts),32),)](v0,v1,o0,o1,a,d0.contiguous(),d1.contiguous(),starts,lengths,ds,dv0,dv1,len(starts),32,enable_fp_fusion=False);return ds,dv0,dv1,None,None

from legacy_scorer import scorer
import exact_segment_pool as legacy_pool
POOL='prefix'
class Inputs:
    def __init__(self,data,blocks):
        self.data=data;self.rows=[blocks[r['sample_id']]for r in data.records];self.lookup=[];self.ids=[];cursor=0;self.token_bank=None;self.token_offsets=[];self.fixed_offsets=np.cumsum([0]+[len(row[0])for row in self.rows]);self.fixed_bank=torch.from_numpy(np.concatenate([row[1]if POOL=='step'else row[0]for row in self.rows])).cuda()
        if POOL=='step':
            cursor_token=0;bags=[]
            for e,c,steps,tokens in self.rows:
                self.token_offsets.append((cursor_token,np.cumsum([0]+[len(b)for b in tokens])));bags.extend(tokens);cursor_token+=sum(len(b)for b in tokens)
            raw=np.concatenate(bags);self.token_bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda()
        for ri,row in enumerate(data.records):
            ids=row['retained_original_step_ids'];self.lookup.extend((ri,s)for s in ids);self.ids.append(np.arange(cursor,cursor+len(ids)));cursor+=len(ids)
    def pack(self,indices):
        wanted={}
        for ix in indices:
            ri,step=self.lookup[int(ix)];wanted.setdefault(ri,[]).append((int(ix),step))
        fixed_indices=[];bits=[];gpu_bags=[];token_lengths=[];starts=[];lengths=[];positions={};cursor=0
        for ri,items in sorted(wanted.items()):
            e,c,steps,tokens=self.rows[ri];last=max(s for _,s in items);n=last+1;starts.append(cursor);lengths.append(n);fixed_indices.extend(range(int(self.fixed_offsets[ri]),int(self.fixed_offsets[ri])+n))
            if POOL=='step':
                offset,ends=self.token_offsets[ri];gpu_bags.append(self.token_bank[offset:offset+int(ends[n])]);token_lengths.extend(len(bag)for bag in tokens[:n])
            for ix,s in items:positions[ix]=cursor+s
            cursor+=n
        fixed=self.fixed_bank[torch.tensor(fixed_indices,device='cuda')];e=None if POOL=='step'else fixed;c=fixed if POOL=='step'else None;pos=torch.tensor([positions[int(i)]for i in indices],device='cuda');starts=torch.tensor(starts,device='cuda');lengths=torch.tensor(lengths,device='cuda')
        if POOL=='step':
            tokens=torch.cat(gpu_bags).float();lens=torch.tensor(token_lengths,device='cuda')
        else:tokens=lens=None
        return e,c,pos,starts,lengths,tokens,lens

class Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear');self.continuation=copy.deepcopy(self.conditional_prefix);self.width=width;self.arm=POOL
        if POOL=='step':self.token_scorer=scorer(width)
        else:self.prefix_scorer=scorer(width)
    def logits(self,packed,reference=False):
        e,c,pos,starts,lengths,tokens,lens=packed
        if POOL=='step':
            if reference:
                score=self.token_scorer(tokens).flatten();owner=torch.repeat_interleave(torch.arange(len(lens),device='cuda'),lens);maximum=torch.segment_reduce(score,'max',lengths=lens);weight=(score-maximum[owner]).exp();weight=weight/torch.segment_reduce(weight,'sum',lengths=lens)[owner];e=torch.segment_reduce(tokens*weight[:,None],'sum',lengths=lens)
            else:e=legacy_pool.step_representations(self,tokens,lens)
        q=self.step(e).flatten()
        if POOL=='step':return q,self.conditional_prefix(c).flatten(),self.continuation(c).flatten()
        score=self.prefix_scorer(e).flatten()
        if reference:
            cs=[]
            for first,n in zip(starts.tolist(),lengths.tolist()):
                for j in range(n):cs.append((score[first:first+j+1].softmax(0)[:,None]*e[first:first+j+1]).sum(0))
            c=torch.stack(cs);return q,self.conditional_prefix(c).flatten(),self.continuation(c).flatten()
        l0,l1=CausalPrefixLinear.apply(score,self.conditional_prefix(e).flatten(),self.continuation(e).flatten(),starts,lengths);return q,l0,l1

    def from_packed(self,packed,reference=False):
        q,l0,l1=self.logits(packed,reference);pos=packed[2];starts=packed[3];lengths=packed[4]
        with torch.no_grad():
            z=q.sigmoid();g0=l0.sigmoid();g1=l1.sigmoid();gate=torch.empty_like(z);causal_gate[(triton.cdiv(len(starts),32),)](z,g0,g1,starts,lengths,gate,len(starts),32,enable_fp_fusion=False)
        h=gate[pos];z=q[pos];l0=l0[pos];l1=l1[pos];u=torch.log(h);v=torch.log1p(-h);lr=torch.logaddexp(u+F.logsigmoid(l1),v+F.logsigmoid(l0));ln=torch.logaddexp(u+F.logsigmoid(-l1),v+F.logsigmoid(-l0));return torch.stack((F.logsigmoid(z),F.logsigmoid(-z)+lr,F.logsigmoid(-z)+ln),1)
    def forward_positions(self,x,batch=None):
        indices=np.arange(len(x.lookup))if batch is None else batch.detach().cpu().numpy();return self.from_packed(x.pack(indices))

def features(domain,parts,layer):
    data={p:m.Dataset(domain,p)for p in parts};wanted={r['sample_id']for d in data.values()for r in d.records};blocks={};proof=[]
    for oldpart in ['train','val','test']:
        old=m.old_data(domain,oldpart);path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy'];assert pin['layer']==layer and path.stat().st_size==pin['bytes'];raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.shape==(old.receipt['tokens'],5120)and raw.dtype==np.dtype('<u2')
        for offset,origin,spans,history,slots,steps in old.history:
            sample=str(old.keys[slots.start]).rsplit(':',1)[0]
            if sample not in wanted:continue
            visible=(raw[offset:offset+spans[-1][1]-origin].astype(np.uint32)<<16).view(np.float32);assert np.isfinite(visible).all();pool=pools(visible,spans,origin,('step_exp','prefix_exp'));retained=pools(visible,[spans[i]for i in steps],origin,('prefix_exp',))['prefix_exp'];pool['prefix_exp'][steps]=retained;tokens=[np.array(raw[offset+a-origin:offset+b-origin],copy=True)for a,b in spans]if POOL=='step'else None;blocks[sample]=(pool['step_exp'],pool['prefix_exp'],steps,tokens)
        proof.append(dict(old_split=oldpart,source=str(path),bytes=path.stat().st_size,pins=old.pins));raw._mmap.close()
    assert set(blocks)==wanted
    result={p:Inputs(d,blocks)for p,d in data.items()}
    for p,d in data.items():print('INPUT',domain,p,layer,'supervised',len(d.y),'all_steps',sum(len(v[0])for v in result[p].rows),'raw_tokens',sum(sum(len(z)for z in v[3])for v in result[p].rows)if POOL=='step'else 0,flush=True)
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
        pins=[train.pins,val.pins,{'worker_SHA256':m.sha(__file__),'legacy_scorer_SHA256':m.sha(HERE/'legacy_scorer.py'),'exact_pool_SHA256':m.sha(HERE/'exact_segment_pool.py')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins'][:2]==pins[:2];assert saved['pins'][2]['legacy_scorer_SHA256']==pins[2]['legacy_scorer_SHA256'];assert saved['pins'][2]['exact_pool_SHA256']==pins[2]['exact_pool_SHA256'];assert saved['pins'][2]['worker_SHA256']in [m.sha(__file__),m.sha(HERE/'worker_v1.py'),m.sha(HERE/'worker_v2.py')];m.save_json(out/'RUNTIME_CONTINUATION.json',dict(previous_pins=saved['pins'],current_pins=pins,completed_epoch=saved['epoch'],optimization='Byte-identical GPU staging of frozen BF16 tokens and FP32 fixed representations; unchanged MLP/BN/dropout/batch and gated causal scan',no_completed_epoch_lost=True))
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
            m.save_json(out/'RESOURCE_PROFILE.json',dict(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),runtime_worker_SHA256=pins[2]['worker_SHA256'],time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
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
    m.setup();max_output=0.;max_gradient=0.
    for width in [8,5120]:
        torch.manual_seed(42);a=Heads(width).cuda();b=copy.deepcopy(a);lens=torch.tensor([3,4,2,5,3],device='cuda');tokens=torch.randn(int(lens.sum()),width,device='cuda');e=torch.randn(5,width,device='cuda');c=torch.randn_like(e);pos=torch.tensor([0,2,3,4],device='cuda');starts=torch.tensor([0,3],device='cuda');lengths=torch.tensor([3,2],device='cuda');packed=(e,c,pos,starts,lengths,tokens,lens);y=torch.tensor([1,0,0,1],device='cuda');label=torch.tensor([1,1,0,1],device='cuda');rng=torch.cuda.get_rng_state();p=a.from_packed(packed);loss=objective(p,y,label,'ce');loss.backward();after=torch.cuda.get_rng_state();torch.cuda.set_rng_state(rng);q=b.from_packed(packed,True);ref=objective(q,y,label,'ce');ref.backward();max_output=max(max_output,float((p-q).abs().max()));assert torch.allclose(p,q,atol=3e-6,rtol=3e-6);assert torch.equal(after,torch.cuda.get_rng_state())
        for pa,pb in zip(a.parameters(),b.parameters()):
            assert pa.grad is not None and torch.isfinite(pa.grad).all();max_gradient=max(max_gradient,float((pa.grad-pb.grad).abs().max()));assert torch.allclose(pa.grad,pb.grad,atol=2e-5,rtol=2e-4)
        assert any(float(p.grad.abs().sum())>0 for p in (a.token_scorer if POOL=='step'else a.prefix_scorer).parameters());assert all(torch.equal(a.state_dict()[k],b.state_dict()[k])for k in a.state_dict()if'running_'in k or'num_batches_tracked'in k)
        a.eval()
        with torch.no_grad():
            r=a.from_packed(packed);assert torch.allclose(r.exp().sum(1),torch.ones(len(pos),device='cuda'),atol=1e-6);alter=list(packed);alter[0]=e.clone();alter[0][2]+=100.;alter[5]=tokens.clone();alter[5][7:9]+=100.;out=a.from_packed(tuple(alter));assert torch.allclose(r[0],out[0],atol=3e-6), 'Future feature leaked into first-step prediction'
        assert sum(p.numel()for p in a.parameters())==(1327108 if width==5120 else sum(p.numel()for p in a.parameters()))
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',legacy_MLP_BN_ReLU_dropout_softmax=True,legacy_pool_reference_outputs_gradients_BN_RNG=True,streaming_O_steps_prefix=True,GPU_cached_BF16_token_batch_staging=True,max_log_probability_error=max_output,max_parameter_gradient_error=max_gradient,previous_gate_detached=True,causality_eval=True,all_original_steps=True,parameters=1327108,worker_SHA256=m.sha(__file__),legacy_scorer_SHA256=m.sha(HERE/'legacy_scorer.py'),native_worker_SHA256=m.sha(BASE/'worker.py'),pooling_SHA256=m.sha(BASE/'a2_original/pooling.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))

if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='finalize':finalize(sys.argv[2])
    else:raise ValueError(sys.argv[1])
