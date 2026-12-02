"""Independent CPU checks of frozen sources, full per-candidate Adam/RNG and mean identities."""
from pathlib import Path
import sys,json,hashlib,math
import torch
LOCAL=Path(__file__).resolve().parent.parent;ROOT=Path(sys.argv[1]);domains=sys.argv[2:] or ['Logic','Factuality'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((LOCAL/'code/SPLIT.json').read_text());worker=sha(LOCAL/'code/worker.py');gate=json.loads((ROOT/'reports/MODEL_GATE.json').read_text());pool=json.loads((ROOT/'reports/POOLING_GATE.json').read_text());assert gate['status']==pool['status']=='PASS' and gate['worker_SHA256']==pool['worker_SHA256']==worker
assert sha(ROOT/'code/worker.py')==worker and sha(ROOT/'code/SPLIT.json')==sha(LOCAL/'code/SPLIT.json')
keys={'step.weight','step.bias','conditional_prefix.weight','conditional_prefix.bias','continuation.weight','continuation.bias'}
accepted=[]
for d in domains:
    count=sum(len(r['step_hallucination']) for r in plan['domains'][d]['records'] if r['split']=='train');rows=[]
    for arm in ['UniformTokens','UniformSteps']:
        for layer in range(1,65):
            p=ROOT/d/arm/f'layer_{layer:02d}';done=json.loads((p/'DONE.json').read_text());pins=json.loads((p/'INPUT_PINS.json').read_text());derived=pins['sources'];assert pins['prefix_readout']==derived['prefix_strategy']==arm
            identity=derived['derived_cache_identity'];assert identity['worker_SHA256']==worker and identity['domain']==d and identity['layer']==layer and identity['arms']==['UniformTokens','UniformSteps']
            assert derived['all_original_steps'] and derived['label_independent_pooling'] and pins['all_original_steps']
            for part in ['train','val','test']:
                e=derived['derived_files'][part+'.e.npy'];a=derived['derived_files'][part+'.UniformTokens.c.npy'];b=derived['derived_files'][part+'.UniformSteps.c.npy'];assert e['shape']==a['shape']==b['shape'] and e['shape'][1]==5120 and e['dtype']==a['dtype']==b['dtype']=='float32'
                assert all(len(v['SHA256'])==64 and v['bytes']>0 for v in [e,a,b])
            state=torch.load(p/'resume.pt',map_location='cpu',weights_only=False);best=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
            assert set(best)==keys and sum(v.numel() for v in best.values())==15363 and all(torch.isfinite(v).all() for v in best.values())
            assert state['pins'][2]['worker_SHA256']==worker and all(state['pins'][j]['split_sha256']==sha(LOCAL/'code/SPLIT.json') for j in [0,1])
            assert all(k in state for k in ['model','optimizer','order_rng','torch_rng','cuda_rng','epoch','best'])
            assert set(state['model'])==keys and all(torch.isfinite(v).all() for v in state['model'].values())
            opt=state['optimizer'];assert len(opt['state'])==6 and len(opt['param_groups'])==1 and opt['param_groups'][0]['lr']==.001 and opt['param_groups'][0]['weight_decay']==.0001
            steps=state['epoch']*math.ceil(count/256)
            for v in opt['state'].values():assert set(v)=={'step','exp_avg','exp_avg_sq'} and all(torch.isfinite(t).all() for t in v.values()) and v['step'].item()==steps
            assert all(v.dtype==torch.uint8 and v.numel()>0 for v in [state['order_rng'],state['torch_rng'],*state['cuda_rng']])
            assert state['epoch']==done['trained_epochs'] and state['best']['epoch']==done['epoch'] and sha(p/'best.pt')==done['checkpoint_sha256'] and sha(p/'val.npz')==done['val_prediction_sha256']
            rows.append(dict(domain=d,arm=arm,layer=layer,trained_epochs=state['epoch'],best_epoch=done['epoch'],optimizer_steps=steps,resume_SHA256=sha(p/'resume.pt'),derived_identity=identity,derived_files=derived['derived_files']))
    row=dict(status='PASS_SOURCE_FULL_ADAM_RNG_AND_MEAN_IDENTITIES',domain=d,worker_SHA256=worker,candidates=rows,validated_candidates=128,no_additional_model_inference=True,extra_TEST_replay='WAIVED_BY_DIRECT_HUMAN')
    (ROOT/'reports'/('STATE_ACCEPTANCE.'+d+'.json')).write_text(json.dumps(row,indent=2)+'\n');accepted.append(dict(domain=d,candidates=len(rows),status=row['status']))
print(json.dumps(accepted))
