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
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARM='NoRecovery'
RUNTIME_WORKER_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
m.HERE=HERE;m.ROOT=ROOT
RUNTIME_READER_SHA256=hashlib.sha256((HERE/'reader.py').read_bytes()).hexdigest()

from reader import FrozenIndexedLinear,CandidateAttention,reference

class Inputs:
    def __init__(self,data,blocks):
        self.data=data;self.rows=[blocks[r['sample_id']]for r in data.records]
        self.lookup=[];self.ids=[];self.offsets=[];bags=[];cursor=0;offset=0
        for ri,(row,raw)in enumerate(zip(data.records,self.rows)):
            ids=row['retained_original_step_ids'];self.lookup.extend((ri,int(s))for s in ids)
            self.ids.append(np.arange(cursor,cursor+len(ids)));cursor+=len(ids)
            self.offsets.append(offset);bags.append(raw[3]);offset+=len(raw[3])
        raw=np.concatenate(bags);self.bank=torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda()
    def pack(self,indices):
        indices=list(map(int,indices));wanted={}
        for ix in indices:
            ri,step=self.lookup[ix];wanted.setdefault(ri,[]).append((ix,step))
        tokens=[];queries=[];ranges=[];token_queries=[];lengths=[];own=[];current=[];order=[];nk=0;nq=0
        for ri,items in sorted(wanted.items()):
            bounds=self.rows[ri][4];offset=self.offsets[ri];last=max(s for _,s in items);end=int(bounds[last,1]);begin=nk;firstq=nq
            tokens.append(np.arange(offset,offset+end,dtype=np.int64))
            ends=bounds[:,1]+offset-1
            for ix,step in items:
                count=step+1;queries.append(ends[:count]);ranges.extend([(begin,begin+int(bounds[step,1]))]*count)
                own.append(nq+step);lengths.append(count);nq+=count;current.append(int(ends[step]));order.append(ix)
            token_queries.append(np.tile(np.asarray([[firstq,nq]],np.int64),(end,1)));nk+=end
        positions={v:i for i,v in enumerate(order)}
        gpu=lambda x:torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.int64)
        return (self.bank,gpu(np.concatenate(tokens)),gpu(np.concatenate(queries)),gpu(ranges),gpu(np.concatenate(token_queries)),gpu(lengths),gpu(own),gpu(current),gpu([positions[i]for i in indices]))

class Heads(nn.Module):
    def __init__(self,width=5120):
        super().__init__();self.width=width;self.rank=16
        self.value=nn.Linear(width,1);self.first_prefix=nn.Linear(width,1)
        self.query=nn.Linear(width,self.rank,bias=False);self.key=nn.Linear(width,self.rank,bias=False)
        self.last_r=None;self.last_rec=None;self.last_has_history=None
    def from_packed(self,x,reference_mode=False):
        bank,tokens,queries,ranges,token_queries,lengths,own,current,order=x
        if reference_mode:
            q=F.linear(bank[queries].float(),self.query.weight)
            kv=F.linear(bank[tokens].float(),torch.cat([self.key.weight,self.value.weight],0))
            a=reference(q,kv,ranges)+self.value.bias
        else:
            q=FrozenIndexedLinear.apply(bank,queries,self.query.weight)
            kv=FrozenIndexedLinear.apply(bank,tokens,torch.cat([self.key.weight,self.value.weight],0))
            a=CandidateAttention.apply(q,kv,ranges,token_queries)+self.value.bias
        z=a[own];history=torch.ones(len(a),device=a.device,dtype=torch.bool);history[own]=False
        inherited=torch.segment_reduce(a.masked_fill(~history,-torch.inf),'max',lengths=lengths)
        first=self.first_prefix(bank[current].float()).squeeze(1)
        inherited=torch.where(lengths==1,first,inherited)
        self.last_r=inherited[order].sigmoid().detach()
        sums=torch.segment_reduce(F.softplus(a).masked_fill(~history,0),'sum',lengths=lengths)
        self.last_rec=(sums/torch.clamp(lengths-1,min=1))[order]
        self.last_has_history=(lengths>1)[order]
        z=z[order];inherited=inherited[order]
        return torch.stack([F.logsigmoid(z),F.logsigmoid(-z)+F.logsigmoid(inherited),F.logsigmoid(-z)+F.logsigmoid(-inherited)],1)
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
        pins=[train.pins,val.pins,{'worker_SHA256':RUNTIME_WORKER_SHA256,'reader':'candidate_end_query_raw_token_attention_rank16','reader_SHA256':m.sha(HERE/'reader.py'),'lambda_rec':int(ARM=='Recovery1')}]
        if resume.exists():
            saved=torch.load(resume,map_location='cuda',weights_only=False);assert saved['pins']==pins
            net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);rng.set_state(saved['order_rng'].cpu());torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start=saved['epoch']+1;best=saved['best']
        for epoch in range(start,101):
            clock=time.time();net.train()
            for ix in torch.randperm(len(y),generator=rng).split(256):
                ix=ix.cuda();opt.zero_grad(set_to_none=True);lp=net.forward_positions(tx,ix);ce=objective(lp,y[ix],c[ix],'ce');mask=(c[ix]==0)&net.last_has_history;rec=net.last_rec[mask].mean()if bool(mask.any())else net.last_rec.sum()*0;loss=ce+int(ARM=='Recovery1')*rec;loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters());opt.step()
            p=predict(net,vx);stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(arm=ARM,domain=domain,layer=layer,epoch=epoch,metrics=stats)
                m.atomic_torch(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
                np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            m.atomic_torch(resume,dict(model=net.state_dict(),optimizer=opt.state_dict(),order_rng=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),epoch=epoch,best=best,pins=pins))
            m.save_json(out/'RESOURCE_PROFILE.json',dict(runtime_worker_SHA256=RUNTIME_WORKER_SHA256,time=time.time(),epoch=epoch,epoch_seconds=time.time()-clock,gpu_peak_bytes=torch.cuda.max_memory_reserved(),host_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            print('EPOCH',domain,layer,epoch,'seconds',time.time()-clock,stats,flush=True)
            if epoch-best['epoch']>=10:break
        m.save_json(out/'DONE.json',dict(best,lambda_rec=int(ARM=='Recovery1'),runtime_worker_SHA256=RUNTIME_WORKER_SHA256,trained_epochs=epoch,checkpoint='best.pt',checkpoint_sha256=m.sha(out/'best.pt'),val_prediction_sha256=m.sha(out/'val.npz')))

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
        torch.manual_seed(42);net=Heads(width).cuda();ref=copy.deepcopy(net)
        bank=torch.randn(31,width,device='cuda').bfloat16()
        # Two trajectories; targets step0, step2 and step1, including an unsupervised history step.
        tokens=torch.arange(31,device='cuda');queries=torch.tensor([2,2,7,12,19,29],device='cuda')
        ranges=torch.tensor([[0,3],[0,13],[0,13],[0,13],[13,31],[13,31]],device='cuda')
        tq=torch.tensor([[0,4]]*13+[[4,6]]*18,device='cuda');lengths=torch.tensor([1,3,2],device='cuda');own=torch.tensor([0,3,5],device='cuda');current=torch.tensor([2,12,29],device='cuda');order=torch.tensor([2,0,1],device='cuda');packed=(bank,tokens,queries,ranges,tq,lengths,own,current,order)
        p=net.from_packed(packed);q=ref.from_packed(packed,True)
        assert torch.allclose(p,q,atol=1e-5,rtol=3e-5)
        assert torch.allclose(p.exp().sum(1),torch.ones(3,device='cuda'),atol=1e-6)
        y=torch.tensor([0,1,0],device='cuda');c=torch.tensor([0,1,1],device='cuda')
        mask=(c==0)&net.last_has_history
        loss=objective(p,y,c,'ce')+net.last_rec[mask].mean();r_loss=objective(q,y,c,'ce')+ref.last_rec[mask].mean();loss.backward();r_loss.backward()
        maxgrad=0.
        for x,z in zip(net.parameters(),ref.parameters()):
            assert x.grad is not None and torch.isfinite(x.grad).all();maxgrad=max(maxgrad,float((x.grad-z.grad).abs().max()));assert torch.allclose(x.grad,z.grad,atol=2e-4,rtol=5e-4),(width,maxgrad)
        expected=sum(F.softplus(ref.value(F.softmax((ref.key(bank[:13].float())@ref.query(bank[7].float()))/4,dim=0)@bank[:13].float())).flatten())if False else None
        # Changing tokens after target step0 leaves its prediction unchanged.
        altered=list(packed);altered[0]=bank.clone();altered[0][3:13]+=10
        with torch.no_grad():changed=net.from_packed(tuple(altered));assert torch.allclose(p[1],changed[1],atol=1e-6)
        # No true history labels are passed to either implementation.
        proof.append({'width':width,'max_parameter_gradient_error':maxgrad,'parameters':sum(x.numel()for x in net.parameters())})
    m.save_json(ROOT/'reports/MODEL_GATE.json',dict(status='PASS',shared_reader=True,rank=16,raw_features=True,causal_current_prefix=True,all_original_history_candidates=True,current_candidate_excluded_from_history=True,first_step_direct_conditional_prefix=True,lambda_arms=[0,1],reference_outputs_and_all_gradients=True,proof=proof,worker_SHA256=RUNTIME_WORKER_SHA256,reader_SHA256=m.sha(HERE/'reader.py'),split_SHA256=m.sha(HERE/'SPLIT.json')))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':
        domain,layer=sys.argv[2],int(sys.argv[3]);loaded=features(domain,['train','val'],layer)
        for arm in ['NoRecovery','Recovery1']:
            ARM=arm;fit(domain,layer,loaded)
        out=ROOT/domain/'PAIR'/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
        m.save_json(out/'DONE.json',{'domain':domain,'layer':layer,'arms':['NoRecovery','Recovery1']})
    elif action=='finalize':ARM=sys.argv[3];finalize(sys.argv[2])
    else:raise ValueError(action)
