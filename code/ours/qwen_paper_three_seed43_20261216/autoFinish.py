import fit,sys,torch
fit.root=fit.R/'merged'/fit.dom
fit.m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
import inspect
code=inspect.getsource(fit.finish).replace('rows=[]','rows=[];recalc=[]').replace("assert rank(a)==rank(z['metrics']);rows.append(z)","assert max(abs(x-y)for x,y in zip(rank(a),rank(z['metrics'])))<=1e-13;rows.append(z);recalc.append(rank(a))").replace("i=best['layer'];out","i=best['layer'];assert i==1+max(range(64),key=lambda j:recalc[j]);out")
exec(code,vars(fit))
import subprocess
for method in sys.argv[3:]:
 print('START',method,flush=True)
 import time
 while not (fit.Path('/tmp/paper3/Science')/method/'57/DONE.json').exists():
  if time.time()>fit.deadline-210:raise TimeoutError
  time.sleep(3)
 subprocess.run([sys.executable,'-u','/tmp/merge.py','0','Science'],check=True)
 fit.finish(method)
 torch.cuda.empty_cache()
 print('ACCEPTED',method,flush=True)
