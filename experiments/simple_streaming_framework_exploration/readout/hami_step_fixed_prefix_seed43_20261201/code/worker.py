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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='HaMIStepFixedPrefix'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT;m.SCRATCH=Path('/tmp/hami_step_fixed_prefix_seed43_20261201')
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

class Inputs:
    def __init__(self,data,blocks,prefix):
        self.data=data;self.rows=[blocks[r['sample_id']]for r in data.records];self.lookup=[];bags=[];self.bounds=[];offset=0
        for ri,(row,raw)in enumerate(zip(data.records,self.rows)):
            self.lookup.extend((ri,int(s))for s in row['retained_original_step_ids'])
            for step in row['retained_original_step_ids']:
                lo,hi=raw[4][step];self.bounds.append((offset+int(lo),offset+int(hi)))
            bags.append(raw[3]);offset+=len(raw[3])
        raw=np.concatenate(bags);self.bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda();self.prefix=prefix.cuda()
        assert len(self.prefix)==len(self.lookup)
    def pack(self,indices):
        indices=list(map(int,indices));lengths=[self.bounds[i][1]-self.bounds[i][0]for i in indices]
        selected=np.concatenate([np.arange(*self.bounds[i],dtype=np.int64)for i in indices])
        return self.bank[torch.as_tensor(selected,device='cuda')].float(),lengths,self.prefix[torch.as_tensor(indices,device='cuda')]

class Heads(nn.Module):
    def __init__(self,width=5120):
        super().__init__();self.scorer=nn.Sequential(nn.Linear(width,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,1));self.conditional_prefix=nn.Linear(width,1)
        self.last_r=None
    def from_packed(self,x):
        tokens,lengths,prefix=x;logits=self.scorer(tokens).flatten();lq=[];lnq=[]
        for values in logits.split(lengths):
            k=int(len(values)*.1)+1;chosen=torch.argsort(values,descending=True,stable=True)[:k];v=values[chosen]
            lq.append(torch.logsumexp(F.logsigmoid(v),0)-__import__('math').log(k));lnq.append(torch.logsumexp(F.logsigmoid(-v),0)-__import__('math').log(k))
        z=self.conditional_prefix(prefix).flatten();self.last_r=z.sigmoid().detach()
        return torch.stack([torch.stack(lq),torch.stack(lnq)+F.logsigmoid(z),torch.stack(lnq)+F.logsigmoid(-z)],1)
    def forward_positions(self,x,batch=None):
        ids=np.arange(len(x.lookup))if batch is None else batch.detach().cpu().numpy()
        return self.from_packed(x.pack(ids))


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
    result={p:Inputs(d,blocks,m.features(d,layer,'cpu')[1])for p,d in data.items()}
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
        torch.manual_seed(42);rng=torch.Generator().manual_seed(42);net=Heads().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
        y,c=[torch.as_tensor(z,device='cuda') for z in [train.y,train.c]];best=None;start=1;resume=out/'resume.pt'
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'HaMI256_BN_ReLU_dropout03_top10pct_plus1_fixedPrefix','reader_SHA256':m.sha(HERE/'reader.py')}]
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
def gate():
    m.setup();net=Heads(8).cuda();net.eval();x=torch.randn(46,8,device='cuda');c=torch.randn(3,8,device='cuda');lengths=[1,10,35]
    p=net.from_packed((x,lengths,c));scores=net.scorer(x).flatten();qs=[]
    for v in scores.split(lengths):qs.append(v.sigmoid().topk(int(.1*len(v))+1).values.mean())
    q=torch.stack(qs);r=net.conditional_prefix(c).flatten().sigmoid();expected=torch.stack([q,(1-q)*r,(1-q)*(1-r)],1)
    assert torch.allclose(p.exp(),expected,atol=2e-7)
    y=torch.tensor([0,1,0],device='cuda');labels=torch.tensor([0,1,1],device='cuda');loss=objective(p,y,labels,'ce');loss.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all()for v in net.parameters())
    import hami_reference
    reference=hami_reference.HaMI(8,256).cuda();reference.net[:-1].load_state_dict(net.scorer.state_dict());reference.eval()
    actual=net.scorer(x).flatten().sigmoid();expected_tokens=reference.net(x).flatten();assert torch.equal(actual,expected_tokens)
    torch.manual_seed(103);net.train();actual=net.scorer(x).flatten().sigmoid()
    torch.manual_seed(103);reference.train();expected_tokens=reference.net(x).flatten();assert torch.equal(actual,expected_tokens)
    net.train();p=net.from_packed((x,lengths,c));assert torch.allclose(p.exp().sum(1),torch.ones(3,device='cuda'),atol=1e-6)
    z=net.from_packed((x,lengths,c));net.eval();a=net.from_packed((x,lengths,c));b=net.from_packed((x,lengths,c));assert torch.equal(a,b)
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=m.sha(HERE/'reader.py'),split_SHA256=m.sha(HERE/'SPLIT.json'),topk_reference=True,ordered_states=True,gradients_finite=True,BN_and_dropout_training_only=True,explicit_error_memory=False,MIL_loss=False))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':finalize(sys.argv[2])
    else:raise ValueError(action)
