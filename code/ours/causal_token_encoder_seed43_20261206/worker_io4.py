import os,sys,json,time,hashlib,fcntl,random,importlib.util,traceback,resource
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from encoder import TokenEncoder,gate

HERE=Path(__file__).resolve().parent
ROOT=Path('/workspace/qwen_relation/results/causal_token_encoder_seed43_20261206')
BASE=Path('/workspace/qwen_relation/results/qwen_random622_streaming_a2_20261120/code')
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'a2_original'))
spec=importlib.util.spec_from_file_location('frozen_source_interfaces',BASE/'worker.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.HERE=HERE
ARM='CausalTokenEncoder64L1'
torch.set_num_threads(1)
def rd(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.pending');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def checkpoint(p,v):
    tmp=p.with_suffix('.pending');torch.save(v,tmp);tmp.replace(p)
def stopped():return time.time()>=rd(ROOT/'BUDGET.json')['deadline']-45 or (ROOT/'STOP').exists()

class RawInputs:
    def __init__(self,domain,layer,parts):
        self.domain=domain;self.layer=layer;self.blocks={};self.arrays=[];self.data={p:m.Dataset(domain,p) for p in parts};self.proof=[]
        wanted={r['sample_id'] for d in self.data.values() for r in d.records}
        if domain=='Science':
            old=Path('/workspace/streaming_hd/ours/hami_step_previous_state_science_seed43_runpod_20261203')
            mf=rd(old/'SCIENCE_MANIFEST.json');close=rd(old/'COPY_CLOSEOUT.json');assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
            self.science={r['sample_id']:r for r in mf['files']};self.science_root=Path(close['destination']);self.science_control=Path('/workspace/.science_copy_control_20261203/verified')
            self.proof=[dict(manifest_sha256=sha(old/'SCIENCE_MANIFEST.json'),copy_acceptance_sha256=sha(old/'COPY_ACCEPTANCE.json'),originals_retained=True)]
        else:
            for part in ['train','val','test']:
                old=m.old_data(domain,part);name=f'layer_{layer:02d}/reasoning_answer.bf16.npy';path=old.root/name;pin=old.receipt['files'][name];assert path.stat().st_size==pin['bytes']
                raw=np.load(path,mmap_mode='r',allow_pickle=False);assert raw.dtype==np.dtype('<u2') and raw.shape==(old.receipt['tokens'],5120);self.arrays.append(raw)
                for offset,origin,spans,history,slots,steps in old.history:
                    sid=str(old.keys[slots.start]).rsplit(':',1)[0]
                    if sid in wanted:self.blocks[sid]=(raw,offset,origin,spans)
                self.proof.append(dict(source=str(path),bytes=path.stat().st_size,pins=old.pins))
            assert set(self.blocks)==wanted
        # Cache exactly the required layer in host RAM; no label-dependent token filtering.
        self.cache={};self.loaded_tokens=0
        def load_row(row):
            sid=row['sample_id'];ids=row['retained_original_step_ids'];end_id=max(ids)
            if domain=='Science':
                pin=self.science[sid];path=self.science_root/pin['relative_path'];st=path.stat();receipt=rd(self.science_control/(sid+'.json'))
                assert receipt['status']=='verified' and receipt['SHA256']==pin['SHA256'] and [st.st_size,st.st_mtime_ns,st.st_ino]==receipt['signature'][:3]
                assert row['native_input_SHA256']==pin['native_input_SHA256']
                raw=np.load(path,mmap_mode='r',allow_pickle=False);assert list(raw.shape)==pin['shape'] and raw.dtype==np.dtype('<u2')
                origin=row['origin'];spans=row['all_spans'];length=spans[end_id][1]-origin;tokens=np.array(raw[layer-1,:length],copy=True);raw._mmap.close()
            else:
                raw,offset,origin,spans=self.blocks[sid];length=spans[end_id][1]-origin;tokens=np.array(raw[offset:offset+length],copy=True)
            assert len(tokens)==length and tokens.shape[1]==5120
            ends=np.asarray([spans[i][1]-origin-1 for i in ids],dtype=np.int64);assert (ends>=0).all() and (ends<length).all()
            tensor=torch.from_numpy(tokens.view(np.int16)).view(torch.bfloat16)
            labels=np.asarray([0 if y else (1 if c else 2) for y,c in zip(row['step_hallucination'],row['prefix_hallucination'])],dtype=np.int64)
            return sid,(tensor,ends,labels),length
        from concurrent.futures import ThreadPoolExecutor
        clock=time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for part,d in self.data.items():
                for sid,item,length in pool.map(load_row,d.records):
                    self.cache[sid]=item;self.loaded_tokens+=length
                print('INPUT_READY',domain,layer,part,len(d.records),'seconds',time.time()-clock,'tokens',self.loaded_tokens,flush=True)
        self.arrays.clear();self.blocks.clear()
    def forward(self,net,row):
        hidden,ends,labels=self.cache[row['sample_id']]
        with torch.autocast('cuda',dtype=torch.bfloat16):logp=net(hidden.to('cuda'),torch.as_tensor(ends,device='cuda'))
        return logp,torch.as_tensor(labels,device='cuda')

@torch.inference_mode()
def predict(net,x,part):
    net.eval();values=[]
    for row in x.data[part].records:
        p,_=x.forward(net,row);values.append(p.exp().cpu().numpy())
    return np.concatenate(values)

def fit(domain,layer):
    out=ROOT/domain/ARM/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'DONE.json').exists():return
        if stopped():return
        start_load=time.time();x=RawInputs(domain,layer,['train','val']);train,val=x.data['train'],x.data['val'];assert not set(train.group)&set(val.group)
        pins=dict(split=sha(HERE/'SPLIT.json'),worker=sha(__file__),model=sha(HERE/'encoder.py'),config=sha(HERE/'config.json'),sources=x.proof)
        write(out/'INPUT_PINS.json',pins)
        torch.manual_seed(42);random.seed(42);np.random.seed(42);rng=np.random.default_rng(42)
        net=TokenEncoder().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001);best=None;epoch0=0
        mid=(out/'mid_epoch.pt').exists()
        resume=out/'mid_epoch.pt' if mid else out/'resume.pt'
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False);assert state['pins']==pins
            net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);best=state['best'];epoch0=state['epoch'];rng.bit_generator.state=state['order_rng'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            if mid:epoch0-=1
        print('FIT_READY',domain,layer,'load_seconds',time.time()-start_load,'tokens',x.loaded_tokens,flush=True)
        for epoch in range(epoch0+1,101):
            if stopped():return
            clock=time.time();net.train()
            if mid:order=state['order'];orderpos=state['next_position'];mid=False
            else:order=rng.permutation(len(train.records)).tolist();orderpos=0
            updates=0
            while orderpos<len(order):
                batch=[];positions=0
                while orderpos<len(order) and (positions<256 or not batch):
                    row=train.records[order[orderpos]];batch.append(row);positions+=len(row['retained_original_step_ids']);orderpos+=1
                opt.zero_grad(set_to_none=True)
                for row in batch:
                    lp,y=x.forward(net,row);loss=torch.nn.functional.nll_loss(lp,y,reduction='sum')/positions;loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                opt.step();updates+=1
                if updates==1:write(out/'FIRST_UPDATE.json',dict(epoch=epoch,seconds=time.time()-clock,supervised_positions=positions,gpu_peak=torch.cuda.max_memory_reserved(),host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
                if stopped():
                    # Resume the exact mid-epoch permutation and next batch, not a new fit.
                    checkpoint(out/'mid_epoch.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order=order,next_position=orderpos,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins))
                    return
            p=predict(net,x,'val');stats=m.a2.val_stats(val,p)
            if best is None or m.a2.rank(stats)>m.a2.rank(best['metrics']):
                best=dict(domain=domain,arm=ARM,layer=layer,epoch=epoch,metrics=stats);checkpoint(out/'best.pt',{k:v.detach().cpu().clone() for k,v in net.state_dict().items()});np.savez_compressed(out/'val.npz',probability=p,position_id=val.keys,y=val.y,c=val.c)
            checkpoint(out/'resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,order_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,pins=pins))
            if (out/'mid_epoch.pt').exists():(out/'mid_epoch.pt').unlink()
            write(out/'PROGRESS.json',dict(epoch=epoch,epoch_seconds=time.time()-clock,metrics=stats,peak_gpu=torch.cuda.max_memory_reserved(),peak_host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,time=time.time()))
            print('EPOCH',domain,layer,epoch,time.time()-clock,stats,flush=True)
            if epoch-best['epoch']>=10:break
        write(out/'DONE.json',dict(best,trained_epochs=epoch,checkpoint_sha256=sha(out/'best.pt'),val_prediction_sha256=sha(out/'val.npz')))

def finalize(domain):
    out=ROOT/domain/ARM
    with (out/'.test.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'TEST_COMPLETE.json').exists():return
        candidates=[rd(out/f'layer_{i:02d}/DONE.json') for i in range(1,65)];selected=max(candidates,key=lambda r:m.a2.rank(r['metrics']));leaf=out/f"layer_{selected['layer']:02d}"
        assert sha(leaf/'best.pt')==selected['checkpoint_sha256'];write(out/'FROZEN.json',selected)
        with np.load(leaf/'val.npz',allow_pickle=False) as z:thresholds=[m.stream.select_threshold(y,s) for y,s in [(z['y'],z['probability'][:,0]),(z['c'],z['probability'][:,:2].sum(1))]]
        x=RawInputs(domain,selected['layer'],['test']);d=x.data['test'];net=TokenEncoder().cuda();net.load_state_dict(torch.load(leaf/'best.pt',map_location='cpu',weights_only=True))
        assert not (out/'TEST_STARTED.json').exists(),'Once TEST started: inspect saved artifacts, never blindly replay'
        write(out/'TEST_STARTED.json',dict(selection=selected,time=time.time()));p=predict(net,x,'test')
        np.savez_compressed(out/'test.npz',position_id=d.keys,y=d.y,c=d.c,step=p[:,0],prefix=p[:,:2].sum(1),probability=p)
        metrics={k:m.stream.evaluate_metrics(y,s,thresholds[i]) for i,(k,y,s) in enumerate([('step',d.y,p[:,0]),('prefix',d.c,p[:,:2].sum(1))])}
        write(out/'TEST_COMPLETE.json',dict(status='FROZEN_TEST_SAVED_PENDING_INDEPENDENT_ACCEPTANCE',metrics=metrics,selection=selected,prediction_sha256=sha(out/'test.npz')))

if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':write(ROOT/'reports/MODEL_GATE.json',dict(gate('cuda'),worker_SHA256=sha(__file__),model_SHA256=sha(HERE/'encoder.py'),parameters=sum(p.numel() for p in TokenEncoder().parameters())))
    elif action=='fit':fit(sys.argv[2],int(sys.argv[3]))
    elif action=='finalize':finalize(sys.argv[2])
