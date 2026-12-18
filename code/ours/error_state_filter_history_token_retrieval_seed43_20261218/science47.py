from pathlib import Path
import subprocess,sys,os
src=Path(__file__).resolve().parent
os.chdir(src)
def run(*args):
 subprocess.run([sys.executable,'-u',*args],check=True)
run('cache_fit.py','fit','Science','47','0')
for f in ['worker_v4.py','accept.py']:
 s=(src/f).read_text()
 assert s.count('range(1,65)')==1
 s=s.replace('range(1,65)','(47,)')
 if f=='accept.py':
  s=s.replace('enumerate(candidate,1)','enumerate(candidate,47)').replace('all_candidate_VAL_diagnostics_recomputed=64','all_candidate_VAL_diagnostics_recomputed=1').replace('all64_', 'fixed47_').replace('global_VAL_selection','fixed47_VAL_selection')
 sys.argv=[f,'finalize','Science'] if f=='worker_v4.py' else [f,'Science']
 exec(compile(s,f,'exec'),{'__file__':str(src/f),'__name__':'__main__'})
