from pathlib import Path
import runpy,io,contextlib,json
stream=io.StringIO()
with contextlib.redirect_stdout(stream):runpy.run_path('tmp/hstate_check.py',run_name='__main__')
rows=[json.loads(line)for line in stream.getvalue().splitlines()if line.startswith('{')]
closed_path=Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202/runtime/PRE_CLOSED_PODS.json');closed=json.loads(closed_path.read_text())if closed_path.exists()else[]
assert len(rows)==4-len(closed)
v=dict(time=rows[0]['time'],completed=rows[0]['counts'],TEST=rows[0]['TEST'],cards=[dict(slot=r['slot'],gpu=r['gpu'],active=[f"{a['domain']}L{a['layer']}"for a in r['active']],entries=r.get('entries'),host_admission=r.get('host_admission'),epochs=[dict(domain=x['domain'],layer=x['layer'],epoch=x['epoch'],seconds=round(x['seconds'],1))for x in r['profiles']],alive=r['controller']['alive'],failures=r['failures'])for r in rows])
print(json.dumps(v));Path('experiments/simple_streaming_framework_exploration/structure/hami_step_previous_state_seed43_20261202/runtime/SUMMARY_LATEST.json').write_text(json.dumps(v,indent=2)+'\n')
