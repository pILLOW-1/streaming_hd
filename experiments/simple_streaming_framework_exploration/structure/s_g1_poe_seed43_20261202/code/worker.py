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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='Sg1PoE'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/s_g1_poe_seed43_20261202')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

from reader import Sg1Heads
Heads=Sg1Heads

class Inputs:
    def __init__(self,data,e,c,pos,starts):
        assert e.shape==c.shape
        self.local=e.cuda();self.prefix=c.cuda();self.lookup=[];cursor=0
        for row in data.records:
            ids=row['retained_original_step_ids'];begin=int(starts[int(pos[cursor])]);self.lookup.extend((begin,int(step))for step in ids);cursor+=len(ids)
    def pack(self,indices):
        indices=list(map(int,indices));wanted={}
        for ix in indices:
            first,step=self.lookup[ix];wanted.setdefault(first,[]).append((ix,step))
        es=[];cs=[];starts=[];lengths=[];positions={};selection={};cursor=0
        for ri,(first,items)in enumerate(sorted(wanted.items())):
            n=max(step for _,step in items)+1;es.append(self.local[first:first+n]);cs.append(self.prefix[first:first+n]);starts.append(cursor);lengths.append(n)
            for ix,step in items:positions[ix]=cursor+step;selection[ix]=(ri,step)
            cursor+=n
        gpu=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.int64)
        return torch.cat(es),torch.cat(cs),starts,lengths,gpu([positions[i]for i in indices]),gpu([selection[i]for i in indices])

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
    data={p:m.Dataset(domain,p)for p in parts};result={};proof=[]
    for part,d in data.items():
        e,c,pos,starts=m.features(d,layer,'cpu');all_c,gaps=full_prefix(domain,d,e,c,pos,starts,layer);assert torch.equal(all_c[pos],c)
        result[part]=Inputs(d,e,all_c,pos,starts);proof.append(dict(split=part,pins=d.pins,positions=len(d.y),all_original_steps=len(e),retained_Prefix_bitwise_reused=True,gap_Prefix=gaps,source='verified_native_fixed_exponential_readouts_with_original_gap_Prefix'))
        print('INPUT',domain,part,layer,'positions',len(d.y),'all_original_steps',len(e),'gaps',sum(x['gap_steps']for x in gaps),flush=True)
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
        cache_root=m.SCRATCH/domain/f'layer_{layer:02d}';cache_bytes=sum(p.stat().st_size for p in cache_root.rglob('*')if p.is_file());torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'g1_PoE_detached_q_and_previous_Prefix_GRU_input2_hidden4','reader_SHA256':m.sha(HERE/'reader.py')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time();net.train()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);lp=net.forward_positions(tx,ix);ce=objective(lp,y[ix],c[ix],'ce');aux_p=(net.last_gate.detach()*(1-y[ix].float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,c[ix].float(),reduction='none')).mean();loss=ce+aux_p;loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());opt.step()
            p=predict(net,vx);stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(arm=ARM,domain=domain,layer=layer,epoch=epoch,metrics=stats)
                m.atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            m.atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=pins))
            m.save_json(out/'RESOURCE_PROFILE.json',dict(runtime_worker_SHA256=RUNTIME_WORKER_SHA256,time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),cache_peak_bytes=cache_bytes,host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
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
    from types import SimpleNamespace
    m.setup();proof=[]
    for width in [8,5120]:
        torch.manual_seed(42);original=OrderedHeads(width,'linear').cuda();torch.manual_seed(42);net=Heads(width).cuda()
        for k,v in original.state_dict().items():assert torch.equal(v,net.state_dict()[k])
        assert torch.equal(net.continuation.weight,net.conditional_prefix.weight)
        e=torch.randn(6,width);c=torch.randn(6,width);pos=torch.tensor([0,2,4]);starts=torch.tensor([0,0,0,3,3,3]);data=SimpleNamespace(records=[{'retained_original_step_ids':[0,2]},{'retained_original_step_ids':[1]}]);x=Inputs(data,e,c,pos,starts);packed=x.pack([2,0,1]);y=torch.tensor([0,1,0],device='cuda');labels=torch.tensor([1,1,0],device='cuda')
        for initial in [True,False]:
            if not initial:
                with torch.no_grad():net.continuation.weight.add_(.02);net.bias_readout.weight.normal_(0,.1);net.bias_readout.bias.fill_(.1)
            other=Heads(width).cuda();other.load_state_dict(net.state_dict());net.zero_grad(set_to_none=True);other.zero_grad(set_to_none=True)
            out=net.from_packed(packed);ref=other.from_packed(packed,True);torch.testing.assert_close(out,ref,rtol=2e-5,atol=2e-6);torch.testing.assert_close(net.last_gate,other.last_gate,rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(net.last_rollout_bias,net.last_bias.detach(),rtol=2e-5,atol=2e-6)
            ce=objective(out,y,labels,'ce');aux=(net.last_gate.detach()*(1-y.float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,labels.float(),reduction='none')).mean()
            hist=list(net.history.parameters())+list(net.bias_readout.parameters());main=list(net.step.parameters())+list(net.conditional_prefix.parameters())+list(net.continuation.parameters())
            assert all(g is None for g in torch.autograd.grad(ce,hist,retain_graph=True,allow_unused=True))
            assert all(g is None for g in torch.autograd.grad(aux,main,retain_graph=True,allow_unused=True))
            assert not net.last_gate.requires_grad and net.last_gate[1]==0
            ref_loss=objective(ref,y,labels,'ce')+(other.last_gate.detach()*(1-y.float())*F.binary_cross_entropy_with_logits(other.last_bias_prefix,labels.float(),reduction='none')).mean()
            (ce+aux).backward();ref_loss.backward();maxerr=0.
            for(name,p),(oname,q)in zip(net.named_parameters(),other.named_parameters()):
                assert name==oname and p.grad is not None and q.grad is not None and torch.isfinite(p.grad).all();torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=2e-6);maxerr=max(maxerr,float((p.grad-q.grad).abs().max()))
            if initial:
                expected=original(torch.cat((e[pos][[2,0,1]],c[pos][[2,0,1]]),1).cuda());torch.testing.assert_close(out,expected,rtol=2e-5,atol=2e-6)
                assert all(torch.count_nonzero(p.grad)==0 for p in net.history.parameters())and net.bias_readout.weight.grad.abs().sum()>0
            else:assert sum(float(p.grad.abs().sum())for p in net.history.parameters())>0
            proof.append(dict(width=width,initial=initial,parameters=sum(p.numel()for p in net.parameters()),max_logprob_error=float((out-ref).detach().abs().max()),max_all_parameter_gradient_error=maxerr,CE_bias_gradients_absent=True,aux_main_gradients_absent=True,both_GRU_inputs_detached=True,full_GRU_BPTT_reference_verified=True))
        before=net.forward_positions(x).detach().clone();saved_e=x.local.clone();saved_c=x.prefix.clone()
        with torch.no_grad():x.local[5]+=100;x.prefix[5]+=100
        assert torch.equal(before,net.forward_positions(x));x.local.copy_(saved_e);x.prefix.copy_(saved_c)
        with torch.no_grad():x.local[1]+=10;x.prefix[1]+=10
        changed=net.forward_positions(x).detach();assert not torch.equal(before[1],changed[1]),'Unsupervised original intermediate steps participate'
        torch.testing.assert_close(before[0],changed[0],rtol=0,atol=0);torch.testing.assert_close(before[2],changed[2],rtol=0,atol=0)
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',proof=proof,worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=RUNTIME_READER_SHA256,split_SHA256=m.sha(HERE/'SPLIT.json'),Prefix_BCE_full_batch_mean=True,GRU_inputs_are_explicitly_detached=True,current_Step_alarm_included=True,previous_Prefix_is_own_predicted=True,first_gate_zero=True,all_original_steps_including_unsupervised_gaps=True,no_true_history_labels_in_forward=True,initial_S_equivalence=True,TEST_model_replayed=False))

def fit_pair(domain,layer):
    fit(domain,layer);out=ROOT/domain/'PAIR'/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True);m.save_json(out/'DONE.json',dict(domain=domain,layer=layer,arms=['Sg1PoE'],runtime_worker_SHA256=RUNTIME_WORKER_SHA256))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit_pair(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':ARM=sys.argv[3];finalize(sys.argv[2])
    else:raise ValueError(action)
