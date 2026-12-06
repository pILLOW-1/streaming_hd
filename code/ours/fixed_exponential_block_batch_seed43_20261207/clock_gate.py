"""Pure control-clock gate, no scientific inference or optimizer steps."""
import worker_clock as w
from pathlib import Path
from types import SimpleNamespace
import tempfile,json
def main():
 real_root=w.ROOT;real_time=w.time;original_rd=w.rd;clock=[10.];reads=[0]
 with tempfile.TemporaryDirectory(prefix='fixed_block_clock_')as d:
  p=Path(d);(p/'BUDGET.json').write_text(json.dumps(dict(deadline=110.)))
  def rd(path):reads[0]+=1;return original_rd(path)
  w.ROOT=p;w.rd=rd;w.time=SimpleNamespace(time=lambda:clock[0])
  assert not w.stopped()
  for i in range(10000):assert not w.stopped()
  assert reads[0]==1
  (p/'STOP').touch();clock[0]=10.5;assert not w.stopped();clock[0]=11.01;assert w.stopped()
  (p/'STOP').unlink();clock[0]=12.02;assert not w.stopped()
  clock[0]=65.;assert w.stopped()and reads[0]==1
 w.ROOT=real_root;w.time=real_time;w.rd=original_rd
 w.write(real_root/'reports/CACHED_CLOCK_GATE.json',dict(status='PASS',deadline_queries_per_batch=True,one_immutable_budget_read=True,STOP_max_latency_seconds=1,hard_deadline_minus45_preserved=True,synthetic_control_checks=10005,model_calls=0))
 print('CACHED_CLOCK_GATE_PASS',flush=True)
if __name__=='__main__':main()
