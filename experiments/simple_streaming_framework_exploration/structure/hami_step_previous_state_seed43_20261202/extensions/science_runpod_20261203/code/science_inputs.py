"""Bit-preserving native Science input adapter; original HaMI/Prefix math."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from reader_host import Inputs

def layer_tokens(pin,path,layer,cache):
    entry=cache.get(pin['sample_id'])
    if entry:
        file=Path(entry['cache']);st=file.stat();src=path.stat()
        assert [st.st_size,st.st_mtime_ns,st.st_ino]==entry['signature']
        assert [src.st_size,src.st_mtime_ns,src.st_ino]==entry['source_signature']
        assert entry['source_SHA256']==pin['SHA256']
        raw=np.load(file,mmap_mode='r',allow_pickle=False)
        assert list(raw.shape)==pin['shape'][1:] and raw.dtype==np.dtype('<u2')
        return raw,raw
    raw=np.load(path,mmap_mode='r',allow_pickle=False)
    assert list(raw.shape)==pin['shape'] and raw.dtype==np.dtype('<u2')
    return raw,raw[layer-1]

class ScienceInputs(Inputs):
    def get_prefix(self,positions):
        if self.prefix.device.type=='cpu' and self.prefix.is_pinned() and len(positions)>1024:
            # Histories are contiguous within each trajectory. Copy those pinned
            # spans directly, avoiding a large unpinned CPU advanced-index tensor.
            ids=np.asarray(positions,dtype=np.int64)
            cuts=np.r_[0,np.flatnonzero(np.diff(ids)!=1)+1,len(ids)]
            result=torch.empty((len(ids),self.prefix.shape[1]),device='cuda',dtype=self.prefix.dtype)
            for a,b in zip(cuts[:-1],cuts[1:]):
                first=int(ids[a]);result[int(a):int(b)].copy_(self.prefix[first:first+int(b-a)],non_blocking=True)
            return result
        ids=torch.as_tensor(positions,device=self.prefix.device)
        return self.prefix[ids].cuda()
    def tokens(self,positions):
        lengths=[self.bounds[int(i)][1]-self.bounds[int(i)][0] for i in positions]
        ids=np.concatenate([np.arange(*self.bounds[int(i)],dtype=np.int64) for i in positions])
        return self.bank[torch.as_tensor(ids,device=self.bank.device)].cuda().float(),lengths

def build(data,layer,pools,here):
    accept=json.loads((here/'COPY_ACCEPTANCE.json').read_text());close=json.loads((here/'COPY_CLOSEOUT.json').read_text())
    assert accept['all_recorded_SHA_match_expected'] and accept['all_verified_file_signatures_unchanged']
    assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
    manifest=json.loads((here/'SCIENCE_MANIFEST.json').read_text());files={r['sample_id']:r for r in manifest['files']}
    assert manifest['file_count']==1088 and manifest['logical_bytes']==2381965697024
    assert accept['manifest_SHA256']==hashlib.sha256((here/'SCIENCE_MANIFEST.json').read_bytes()).hexdigest()
    cache={};ready=Path('/opt/science_layer_cache')/f'layer_{layer:02d}'/'READY.json'
    if ready.exists():
        cached=json.loads(ready.read_text())
        assert cached['status']=='VERIFIED_LAYER_SLICE_CACHE' and cached['layer']==layer
        assert cached['manifest_SHA256']==accept['manifest_SHA256']
        cache={r['sample_id']:r for r in cached['rows']};assert len(cache)==1088
    x=ScienceInputs.__new__(ScienceInputs);x.lookup=[];x.bounds=[];x.trajectories=[];x.trajectory_for={}
    n_tokens=sum(sum(b-a for a,b in r['all_spans'][:max(r['retained_original_step_ids'])+1]) for r in data.records)
    bank=np.empty((n_tokens,5120),np.uint16);prefix=[];cursor=0;offset=0
    for row in data.records:
        pin=files[row['sample_id']];path=Path(close['destination'])/pin['relative_path']
        assert path.stat().st_size==pin['bytes'] and row['native_input_SHA256']==pin['native_input_SHA256']
        assert pin['native_span']==[row['origin'],row['end']]
        raw,tokens=layer_tokens(pin,path,layer,cache)
        n=max(row['retained_original_step_ids'])+1;spans=row['all_spans'][:n];origin=row['origin']
        x.lookup.extend(cursor+int(i) for i in row['retained_original_step_ids']);x.trajectories.append((cursor,n))
        for i,(a,b) in enumerate(spans):
            lo,hi=a-origin,b-origin;assert 0<=lo<hi<=len(tokens)
            bank[offset:offset+hi-lo]=tokens[lo:hi];x.bounds.append((offset,offset+hi-lo));offset+=hi-lo;x.trajectory_for[cursor+i]=(cursor,n)
        visible=(np.asarray(tokens[:spans[-1][1]-origin],dtype=np.uint32)<<16).view(np.float32)
        assert np.isfinite(visible).all()
        pooled=pools(visible,spans,origin,('prefix_exp',))['prefix_exp']
        ids=row['retained_original_step_ids']
        if len(ids)!=n:
            retained=pools(visible,[spans[i] for i in ids],origin,('prefix_exp',))['prefix_exp'];pooled[ids]=retained
        prefix.append(pooled);cursor+=n;raw._mmap.close()
    assert offset==n_tokens and len(x.bounds)==cursor and len(x.lookup)==len(data.y)
    x.bank=torch.from_numpy(bank.view(np.int16)).view(torch.bfloat16)
    x.prefix=torch.from_numpy(np.concatenate(prefix))
    if data.part=='train':
        x.bank=x.bank.cuda();x.prefix=x.prefix.pin_memory()
    else:x.bank=x.bank.pin_memory();x.prefix=x.prefix.pin_memory()
    print('INPUT_READY',data.part,layer,len(x.lookup),cursor,n_tokens,flush=True)
    return x,dict(part=data.part,layer=layer,manifest_SHA256=accept['manifest_SHA256'],private_plan_SHA256=hashlib.sha256((here/'SPLIT.json').read_bytes()).hexdigest(),packed_step_tokens_bit_preserving=True,Prefix_includes_full_original_visible_context=True,original_unsupervised_steps_preserved=True,training_BN_membership_unchanged=True,bank_device=str(x.bank.device),originals_untouched=True,verified_local_cache_used=bool(cache))
