"""Direct-human exception: retire only completed, strictly VAL-dominated e caches."""
from pathlib import Path
import json,time,fcntl
ROOT=Path('/workspace/qwen_relation/results/streaming_post_error_inclusive_seed43_20261206')
def run():
 lock=(ROOT/'control/retire_e.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:lock.close();return dict(busy=True)
 with lock:
  done=[json.loads(f.read_text())for f in(ROOT/'Science/step').glob('layer_*/DONE.json')]
  if not done:return dict(files=0,bytes=0)
  best=max((d['AUROC'],d['AP'])for d in done);keep=[d['layer']for d in done if(d['AUROC'],d['AP'])==best];retired=[]
  for d in done:
   if(d['AUROC'],d['AP'])>=best:continue
   leaf=ROOT/'features/Science'/f"layer_{d['layer']:02d}";assert str(leaf.resolve()).startswith(str((ROOT/'features/Science').resolve())+'/')
   for part in ['train','val']:
    p=leaf/(part+'.e.npy');meta=leaf/(part+'.READY.json')
    if not p.exists()or not meta.exists():continue
    assert not p.is_symlink();v=json.loads(meta.read_text());pin=v['files']['e'];st=p.stat();assert st.st_size==pin['bytes']
    # This completed candidate can never be the final teacher: a strictly better
    # already-completed VAL candidate remains in the same immutable sweep.
    item=dict(time=time.time(),layer=d['layer'],part=part,path=str(p.relative_to(ROOT)),bytes=st.st_size,SHA256=pin['SHA256'],rank=[d['AUROC'],d['AP']],strictly_dominated_by=list(best),retained_best_layers=keep,authorization='Direct human permits own dominated e cache retirement and same rule for subsequent layers')
    p.unlink();pin.update(retired_redundant_e=True,retired_UTC_epoch=item['time'],original_token_source_retained=True,reason='Completed and strictly VAL dominated; cannot become selected teacher')
    q=meta.with_suffix('.retirement_pending');q.write_text(json.dumps(v,indent=2));q.replace(meta)
    with(ROOT/'control/E_POOL_RETIREMENT.jsonl').open('a')as f:f.write(json.dumps(item)+'\n')
    retired.append(item)
  return dict(time=time.time(),files=len(retired),bytes=sum(x['bytes']for x in retired),retained_best_layers=keep,raw_tokens_all_c_pools_and_models_preserved=True)
if __name__=='__main__':print(json.dumps(run()))
