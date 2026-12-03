"""CPU-only saved state and provenance acceptance; no model forward."""
from pathlib import Path
import sys,json,hashlib,math
import torch
SOURCE=Path(__file__).resolve().parent;ROOT=Path(sys.argv[1]);domains=sys.argv[2:] or ['Logic','Factuality']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((SOURCE/'SPLIT.json').read_text());worker=sha(SOURCE/'worker.py');reader=sha(SOURCE/'reader.py')
gate=json.loads((ROOT/'reports/MODEL_GATE.json').read_text())
assert gate['status']=='PASS' and gate['worker_SHA256']==worker and gate['reader_SHA256']==reader
assert gate['split_SHA256']==sha(SOURCE/'SPLIT.json')==sha(ROOT/'SPLIT.json')
expected={'step.weight':(1,5120),'step.bias':(1,),'conditional_prefix.weight':(1,5120),'conditional_prefix.bias':(1,),'continuation.weight':(1,5120),'continuation.bias':(1,),'query.weight':(16,5120),'key.weight':(16,5120),'residual.weight':(1,5120)}
accepted=[]
for d in domains:
    count=sum(len(r['step_hallucination']) for r in plan['domains'][d]['records'] if r['split']=='train');rows=[]
    for layer in range(1,65):
        p=ROOT/d/'HistoryCurrentQuery'/f'layer_{layer:02d}';done=json.loads((p/'DONE.json').read_text());pins=json.loads((p/'INPUT_PINS.json').read_text())
        assert pins['all_original_steps'] and pins['split_SHA256']==sha(SOURCE/'SPLIT.json')
        assert pins['source_pooling_SHA256']==sha(SOURCE/'a2_original/pooling.py')
        raw=[x for x in pins['sources'] if 'old_split' in x]
        assert {x['old_split'] for x in raw}=={'train','val','test'}
        assert all(x['bytes']>0 and isinstance(x['pins'],dict) and x['pins'] for x in raw)
        state=torch.load(p/'resume.pt',map_location='cpu',weights_only=False);best=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
        assert set(best)==set(expected) and sum(v.numel() for v in best.values())==184323
        for k,v in best.items():assert tuple(v.shape)==expected[k] and torch.isfinite(v).all()
        assert state['pins'][2]['worker_SHA256']==worker and state['pins'][2]['reader_SHA256']==reader
        assert all(state['pins'][j]['split_sha256']==sha(SOURCE/'SPLIT.json') for j in [0,1])
        assert all(k in state for k in ['model','optimizer','order_rng','torch_rng','cuda_rng','epoch','best'])
        assert set(state['model'])==set(expected) and all(torch.isfinite(v).all() for v in state['model'].values())
        opt=state['optimizer'];assert len(opt['state'])==9 and len(opt['param_groups'])==1
        assert opt['param_groups'][0]['lr']==.001 and opt['param_groups'][0]['weight_decay']==.0001
        steps=state['epoch']*math.ceil(count/256)
        for v in opt['state'].values():assert set(v)=={'step','exp_avg','exp_avg_sq'} and all(torch.isfinite(t).all() for t in v.values()) and v['step'].item()==steps
        assert all(v.dtype==torch.uint8 and v.numel()>0 for v in [state['order_rng'],state['torch_rng'],*state['cuda_rng']])
        assert state['epoch']==done['trained_epochs'] and state['best']['epoch']==done['epoch']
        assert sha(p/'best.pt')==done['checkpoint_sha256'] and sha(p/'val.npz')==done['val_prediction_sha256']
        rows.append(dict(layer=layer,trained_epochs=state['epoch'],best_epoch=done['epoch'],optimizer_steps=steps,resume_SHA256=sha(p/'resume.pt')))
    v=dict(status='PASS_SOURCE_FULL_ADAM_RNG',domain=d,validated_candidates=64,worker_SHA256=worker,reader_SHA256=reader,candidates=rows,additional_model_replay='WAIVED_BY_DIRECT_HUMAN',no_model_forward=True)
    (ROOT/'reports'/('STATE_ACCEPTANCE.'+d+'.json')).write_text(json.dumps(v,indent=2)+'\n');accepted.append(dict(domain=d,status=v['status'],candidates=64))
print(json.dumps(accepted))
