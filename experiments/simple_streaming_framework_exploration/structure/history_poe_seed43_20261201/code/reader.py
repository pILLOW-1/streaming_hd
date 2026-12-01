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

