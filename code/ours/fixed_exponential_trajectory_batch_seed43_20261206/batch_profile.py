"""Aggregate batch-size/update-count diagnostic, without model inference."""
import json,math
from pathlib import Path
import numpy as np
HERE=Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206');ROOT=Path('/workspace/qwen_relation/results/fixed_exponential_trajectory_batch_seed43_20261206')
plan=json.loads((HERE/'SPLIT.json').read_text());out={}
for domain in ['Logic','Factuality','Science']:
 lengths=np.array([len(r['retained_original_step_ids']) for r in plan['domains'][domain]['records'] if r['split']=='train']);rng=np.random.default_rng(42);epochs=[]
 for epoch in range(1,6):
  order=rng.permutation(len(lengths));sizes=[];n=0
  for i in order:
   n+=int(lengths[i])
   if n>=256:sizes.append(n);n=0
  if n:sizes.append(n)
  assert sum(sizes)==int(lengths.sum())
  epochs.append(dict(epoch=epoch,updates=len(sizes),mean_positions=float(np.mean(sizes)),max_positions=max(sizes)))
 out[domain]=dict(train_trajectories=len(lengths),train_positions=int(lengths.sum()),position_batch_updates_per_epoch=math.ceil(lengths.sum()/256),first_five_trajectory_epochs=epochs)
(ROOT/'reports/TRAJECTORY_BATCH_PROFILE.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
