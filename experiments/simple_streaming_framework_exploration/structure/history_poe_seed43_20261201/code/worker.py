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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='HistoryPoE'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/history_poe_seed43_20261201')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

class Inputs:
    def __init__(self,data,local,prefix,previous):
        self.lookup=list(range(len(data.y)));self.local=local.cuda();self.prefix=prefix.cuda();self.previous=previous.cuda()
    def pack(self,indices):return self.local[indices],self.prefix[indices],self.previous[indices]

class Heads(OrderedHeads):
    def __init__(self,width=5120):
        super().__init__(width,'linear')
        self.bias_step=nn.Linear(width,1);self.bias_prefix=nn.Linear(width,1)
        nn.init.zeros_(self.bias_step.weight);nn.init.zeros_(self.bias_step.bias);nn.init.zeros_(self.bias_prefix.weight);nn.init.zeros_(self.bias_prefix.bias)
        self.last_r=None;self.last_bias_step=None;self.last_bias_prefix=None
    def from_packed(self,x):
        e,c,previous=x;bs=self.bias_step(previous).flatten();bp=self.bias_prefix(previous).flatten()
        z=self.step(e).flatten()+bs.detach();u=self.conditional_prefix(c).flatten()+bp.detach()
        self.last_bias_step=bs;self.last_bias_prefix=bp;self.last_r=u.sigmoid().detach()
        return torch.stack([F.logsigmoid(z),F.logsigmoid(-z)+F.logsigmoid(u),F.logsigmoid(-z)+F.logsigmoid(-u)],1)
    def forward_positions(self,x,batch=None):
        ix=torch.arange(len(x.lookup),device='cuda')if batch is None else batch.to('cuda')
        return self.from_packed(x.pack(ix))

def features(domain,parts,layer):
    data={p:m.Dataset(domain,p)for p in parts};result={};proof=[]
    for part,d in data.items():
        e,c,pos,starts=m.features(d,layer,'cpu');local=e[pos];previous=torch.zeros_like(c);lookup={str(key):j for j,key in enumerate(d.keys)};missing={}
        for row in d.records:
            sample=row['sample_id']
            for step in row['retained_original_step_ids']:
                target=lookup[f'{sample}:{step}']
                if step==0:continue
                key=f'{sample}:{step-1}'
                if key in lookup:previous[target]=c[lookup[key]]
                else:missing.setdefault(row['old_split'],[]).append((sample,step-1,target))
        recovered=0
        for oldpart,queries in missing.items():
            old=m.old_data(domain,oldpart);path=old.root/f'layer_{layer:02d}/reasoning_answer.bf16.npy';pin=old.receipt['files'][f'layer_{layer:02d}/reasoning_answer.bf16.npy'];assert path.stat().st_size==pin['bytes']and pin['layer']==layer
            raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2')and raw.shape==(old.receipt['tokens'],5120)
            rows={str(old.keys[slots.start]).rsplit(':',1)[0]:(offset,origin,spans)for offset,origin,spans,hist,slots,steps in old.history}
            for sample,prior,target in queries:
                offset,origin,spans=rows[sample];end=spans[prior][1]-origin
                visible=(np.asarray(raw[offset:offset+end]).astype(np.uint32)<<16).view(np.float32)
                value=pools(visible,[spans[prior]],origin,('prefix_exp',))['prefix_exp'][0]
                assert np.isfinite(value).all();previous[target]=torch.from_numpy(value);recovered+=1
            raw._mmap.close()
        assert torch.isfinite(local).all()and torch.isfinite(c).all()and torch.isfinite(previous).all()
        result[part]=Inputs(d,local,c,previous);proof.append(dict(split=part,source='verified_native_fixed_exponential_readouts',pins=d.pins,previous_index='immediately preceding ORIGINAL Step; reset zero only at original Step0',unsupervised_previous_steps_recovered=recovered,positions=len(d.y)))
        print('INPUT',domain,part,layer,'positions',len(d.y),'previous_gap_recoveries',recovered,flush=True)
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
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'zero_initialized_previous_original_Prefix_history_PoE','reader_SHA256':m.sha(HERE/'reader.py')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time();net.train()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);lp=net.forward_positions(tx,ix);ce=objective(lp,y[ix],c[ix],'ce');aux_s=F.binary_cross_entropy_with_logits(net.last_bias_step,y[ix].float());aux_p=((1-y[ix].float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,c[ix].float(),reduction='none')).mean();loss=ce+aux_s+aux_p;loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());opt.step()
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
    m.setup();proof=[]
    for width in [8,5120]:
        torch.manual_seed(42);reference=OrderedHeads(width,'linear').cuda()
        torch.manual_seed(42);net=Heads(width).cuda()
        for k,v in reference.state_dict().items():assert torch.equal(v,net.state_dict()[k]),k
        e=torch.randn(7,width,device='cuda');c=torch.randn(7,width,device='cuda');previous=torch.randn(7,width,device='cuda');previous[0]=0
        p=net.from_packed((e,c,previous));base=reference(torch.cat([e,c],1));assert torch.equal(p,base)
        assert all(torch.count_nonzero(x)==0 for k,x in net.state_dict().items()if k.startswith('bias_'))
        y=torch.tensor([0,1,0,0,1,0,0],device='cuda');labels=torch.tensor([0,1,1,0,1,1,0],device='cuda');ce=objective(p,y,labels,'ce')
        aux=list(net.bias_step.parameters())+list(net.bias_prefix.parameters());main=list(net.step.parameters())+list(net.conditional_prefix.parameters())
        assert all(g is None for g in torch.autograd.grad(ce,aux,allow_unused=True,retain_graph=True))
        loss_aux=F.binary_cross_entropy_with_logits(net.last_bias_step,y.float())+((1-y.float())*F.binary_cross_entropy_with_logits(net.last_bias_prefix,labels.float(),reduction='none')).mean()
        assert all(g is None for g in torch.autograd.grad(loss_aux,main,allow_unused=True,retain_graph=True))
        (ce+loss_aux).backward();assert all(x.grad is not None and torch.isfinite(x.grad).all()for x in net.parameters())
        net.eval();a=net.from_packed((e,c,previous));net.train();b=net.from_packed((e,c,previous));assert torch.equal(a,b)
        with torch.no_grad():net.bias_step.bias.fill_(.4);net.bias_prefix.bias.fill_(-.3)
        z=net.from_packed((e,c,previous));zs=net.step(e).flatten()+net.bias_step(previous).flatten();zp=net.conditional_prefix(c).flatten()+net.bias_prefix(previous).flatten();expected=torch.stack([F.logsigmoid(zs),F.logsigmoid(-zs)+F.logsigmoid(zp),F.logsigmoid(-zs)+F.logsigmoid(-zp)],1);assert torch.equal(z,expected)
        assert torch.allclose(z.exp().sum(1),torch.ones(7,device='cuda'),atol=1e-6)
        # BCE Prefix masking is mean over the original full batch, not mean over eligible positions.
        empty=(torch.zeros(7,device='cuda')*F.binary_cross_entropy_with_logits(net.last_bias_prefix,labels.float(),reduction='none')).mean();assert empty==0
        proof.append(dict(width=width,parameters=sum(x.numel()for x in net.parameters()),bitwise_common_initial_heads=True,zero_bias_initial_predictions_identical=True,CE_to_history_gradient_stopped=True,aux_to_main_gradient_absent=True,train_inference_same_formula=True))
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=m.sha(HERE/'reader.py'),split_SHA256=m.sha(HERE/'SPLIT.json'),proof=proof,Prefix_BCE_full_batch_mean=True,true_history_labels_not_forward_inputs=True))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':finalize(sys.argv[2])
    else:raise ValueError(action)
