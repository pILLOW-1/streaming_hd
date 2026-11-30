"""Same ablation and optimizer, verified retained pools without disk intermediates."""
import sys
import worker_disk as original
import numpy as np
import torch
from pooling import pools
m=original.m;ROOT=original.ROOT;HERE=original.HERE
cache={}
def features(data,layer,device):
    key=(data.domain,layer)
    if key not in cache:
        blocks={};lookup={}
        for part in ['train','val','test']:
            old=m.old_data(data.domain,part)
            e,c=old.features(layer,('step_exp','prefix_exp'))
            blocks[part]=(e.numpy(),c.numpy())
            for i,k in enumerate(old.keys):
                assert str(k) not in lookup;lookup[str(k)]=(part,i)
        cache[key]=(blocks,lookup)
    blocks,lookup=cache[key]
    e=np.empty((len(data.keys),5120),np.float32);c=np.empty_like(e)
    for part in blocks:
        refs=[(i,lookup[str(k)][1])for i,k in enumerate(data.keys)if lookup[str(k)][0]==part]
        slots,ids=map(np.asarray,zip(*refs)) if refs else (np.array([],dtype=int),np.array([],dtype=int))
        for begin in range(0,len(slots),256):
            ix=slots[begin:begin+256];src=ids[begin:begin+256];e[ix]=blocks[part][0][src];c[ix]=blocks[part][1][src]
    local=torch.from_numpy(e).to(device);prefix=torch.from_numpy(c).to(device);ix=torch.arange(len(c),device=device)
    if data.part in ['val','test']:cache.pop(key)
    return local,prefix,ix,ix
def gate():
    proof=[]
    for domain in ['Logic','Factuality']:
        tr=m.Dataset(domain,'train');allowed=set(tr.group);old=m.old_data(domain,'train')
        path=old.root/'layer_01/reasoning_answer.bf16.npy';raw=np.load(path,mmap_mode='r',allow_pickle=False)
        eligible=[x for x in old.history if str(old.keys[x[4]][0]).rsplit(':',1)[0] in allowed]
        picks=[eligible[0],eligible[len(eligible)//2],max(eligible,key=lambda x:x[2][-1][1]-x[1])]
        for offset,origin,spans,history,slots,steps in picks:
            visible=(raw[offset:offset+spans[-1][1]-origin].astype(np.uint32)<<16).view(np.float32)
            retained=[spans[i]for i in steps]
            full=pools(visible,spans,origin,('step_exp',))['step_exp'][steps]
            prefix=pools(visible,retained,origin,('prefix_exp',))['prefix_exp']
            new=pools(visible,retained,origin,('step_exp','prefix_exp'))
            assert np.array_equal(full,new['step_exp']) and np.array_equal(prefix,new['prefix_exp'])
            proof.append(dict(domain=domain,native_tokens=len(visible),retained_steps=len(steps),step_maxabs=0,prefix_maxabs=0))
        raw._mmap.close()
    m.save_json(ROOT/'reports/NO_DISK_FEATURE_GATE.json',dict(status='PASS_NATIVE_TRAIN_RETAINED_POOLS_BITWISE_EQUAL',trajectories=proof,source_pooling_SHA256=m.sha(HERE/'a2_original/pooling.py'),source_architecture_SHA256=m.sha(HERE/'worker_disk.py'),new_loader_SHA256=m.sha(__file__),backbone_forward=False))
m.features=features
if __name__=='__main__':
    action=sys.argv[1]
    if action=='gate':gate()
    elif action=='fit':
        domain,layer=sys.argv[2],int(sys.argv[3]);out=ROOT/domain/'A2'/f'layer_{layer:02d}';out.mkdir(parents=True,exist_ok=True)
        m.save_json(out/'FEATURE_LOADER.json',dict(loader='NATIVE_RETAINED_POOLS_NO_DISK',worker_SHA256=m.sha(__file__),architecture_SHA256=m.sha(HERE/'worker_disk.py')))
        m.fit(domain,'A2',layer)
    elif action=='finalize':m.finalize(sys.argv[2],'A2')
    else:raise ValueError(action)
