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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='PrefixGRUPoE'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/prefix_gru_poe_seed43_20261201')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

from reader import PrefixGRUHeads
Heads=PrefixGRUHeads

class Inputs:
    def __init__(self,data,e,c,pos,starts):
        self.local=e.cuda();self.prefix=c.cuda();self.lookup=[];cursor=0
        for row in data.records:
            ids=row['retained_original_step_ids'];begin=int(starts[int(pos[cursor])]);self.lookup.extend((begin,int(s))for s in ids);cursor+=len(ids)
    def pack(self,indices):
        indices=list(map(int,indices));wanted={}
        for ix in indices:
            first,step=self.lookup[ix];wanted.setdefault(first,[]).append((ix,step))
        blocks=[];starts=[];lengths=[];positions={};selection={};cursor=0
        for ri,(first,items)in enumerate(sorted(wanted.items())):
            n=max(step for _,step in items)+1;blocks.append(self.local[first:first+n]);starts.append(cursor);lengths.append(n)
            for ix,step in items:positions[ix]=cursor+step;selection[ix]=(ri,step)
            cursor+=n
        gpu=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.int64)
        return torch.cat(blocks),self.prefix[gpu(indices)],starts,lengths,gpu([positions[i]for i in indices]),gpu([selection[i]for i in indices])

def features(domain,parts,layer):
    data={p:m.Dataset(domain,p)for p in parts};result={};proof=[]
    for part,d in data.items():
        e,c,pos,starts=m.features(d,layer,'cpu');result[part]=Inputs(d,e,c,pos,starts);proof.append(dict(split=part,pins=d.pins,positions=len(d.y),all_original_step_alarms=len(e),source='verified_native_fixed_exponential_readouts'))
        print('INPUT',domain,part,layer,'positions',len(d.y),'all_original_step_alarms',len(e),flush=True)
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
        torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'detached_alarm_GRU_input1_hidden4','reader_SHA256':m.sha(HERE/'reader.py')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time();net.train()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);lp=net.forward_positions(tx,ix);ce=objective(lp,y[ix],c[ix],'ce');aux_p=((1-y[ix].float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,c[ix].float(),reduction='none')).mean();loss=ce+aux_p;loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());opt.step()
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

def gate():
    from types import SimpleNamespace
    m.setup();proof=[]
    for width in [8,5120]:
        torch.manual_seed(42);reference=OrderedHeads(width,'linear').cuda();torch.manual_seed(42);net=Heads(width).cuda()
        for k,v in reference.state_dict().items():assert torch.equal(v,net.state_dict()[k])
        e=torch.randn(6,width);c=torch.randn(3,width);pos=torch.tensor([0,2,4]);starts=torch.tensor([0,0,0,3,3,3]);d=SimpleNamespace(records=[{'retained_original_step_ids':[0,2]},{'retained_original_step_ids':[1]}]);x=Inputs(d,e,c,pos,starts);p=net.forward_positions(x);base=reference(torch.cat([e[pos],c],1).cuda());torch.testing.assert_close(p,base,rtol=1e-5,atol=1e-6)
        y=torch.tensor([0,1,0],device='cuda');labels=torch.tensor([1,1,0],device='cuda');ce=objective(p,y,labels,'ce');aux=((1-y.float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,labels.float(),reduction='none')).mean();hist=list(net.history.parameters())+list(net.bias_readout.parameters());main=list(net.step.parameters())+list(net.conditional_prefix.parameters())
        assert all(g is None for g in torch.autograd.grad(ce,hist,allow_unused=True,retain_graph=True));assert all(g is None for g in torch.autograd.grad(aux,main,allow_unused=True,retain_graph=True));(ce+aux).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());assert net.bias_readout.weight.grad.abs().sum()>0
        assert all(torch.count_nonzero(p.grad)==0 for p in net.history.parameters())
        with torch.no_grad():net.bias_readout.weight.normal_(0,.1);net.bias_readout.bias.fill_(.1)
        before=net.forward_positions(x).detach();saved=x.local.clone();x.local[1:3]+=10;after=net.forward_positions(x).detach();torch.testing.assert_close(before[0],after[0],atol=1e-6,rtol=1e-6);torch.testing.assert_close(before[2],after[2],atol=1e-6,rtol=1e-6)
        x.local.copy_(saved);x.local[1]+=10;changed=net.forward_positions(x).detach();assert not torch.equal(before[1],changed[1]),'Excluded intermediate original Step alarm must participate';x.local.copy_(saved)
        net.zero_grad(set_to_none=True);out=net.forward_positions(x);loss=((1-y.float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,labels.float(),reduction='none')).mean();loss.backward();assert sum(float(p.grad.abs().sum())for p in net.history.parameters())>0
        proof.append(dict(width=width,parameters=sum(p.numel()for p in net.parameters()),extra_parameters=89,common_main_heads_bitwise_matched=True,initial_bias_zero_restores_baseline=True,CE_history_gradients_absent=True,aux_main_gradients_absent=True,history_gradients_zero_only_at_initial_readout=True,GRU_learns_after_readout_nonzero=True,excluded_original_step_alarms_retained=True,causal_and_trajectory_reset_verified=True))
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',proof=proof,worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=RUNTIME_READER_SHA256,split_SHA256=m.sha(HERE/'SPLIT.json'),Prefix_BCE_full_batch_mean=True,GRU_input_is_detached_predicted_probability=True,current_Step_alarm_included=True,no_true_history_labels_in_forward=True))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':finalize(sys.argv[2])
    else:raise ValueError(action)
