from pathlib import Path
import sys,json
rroot=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202');sys.path.insert(0,str(rroot/'code'));import runpod_control as r
script='''from pathlib import Path
import json,torch,hashlib
root=Path('/workspace/qwen_relation/results/hami_step_previous_state_seed43_20261202');leaf=root/'Logic/HaMIStepPreviousState/layer_02';migration=json.loads((leaf/'VECTORIZED_CONTINUATION.json').read_text());s=torch.load(leaf/'resume.before_vectorization.pt',map_location='cpu',weights_only=False);best=torch.load(leaf/'best.before_vectorization.pt',map_location='cpu',weights_only=True)
plan=json.loads((root/'code/SPLIT.json').read_text());batches=(sum(len(x['retained_original_step_ids'])for x in plan['domains']['Logic']['records']if x['split']=='train')+255)//256
assert int(best['scorer.1.num_batches_tracked'])==s['best']['epoch']*batches;assert int(s['model']['scorer.1.num_batches_tracked'])==s['epoch']*batches
assert all(int(v['step'])==s['epoch']*batches for v in s['optimizer']['state'].values());assert all(hashlib.sha256((leaf/n).read_bytes()).hexdigest()==h for n,h in migration['backups'].items())
v=dict(status='PASS_MIGRATION_BACKUPS_BEST_EPOCH_BN_COUNTERS_ADAM_STEPS_AND_HASHES',epoch=s['epoch'],best_epoch=s['best']['epoch'],batches_per_epoch=batches,optimizer_steps=s['epoch']*batches,model_inference=False);(root/'reports/TAIL_BACKUP_AUDIT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
''';v=json.loads(r.python(0,script,35));(rroot/'result/TAIL_BACKUP_AUDIT.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
