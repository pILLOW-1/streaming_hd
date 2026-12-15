import fit,sys,torch
fit.root=fit.R/'merged'/fit.dom
fit.m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
import inspect
code=inspect.getsource(fit.finish).replace('rows=[]','rows=[];recalc=[]').replace("assert rank(a)==rank(z['metrics']);rows.append(z)","assert max(abs(x-y)for x,y in zip(rank(a),rank(z['metrics'])))<=1e-13;rows.append(z);recalc.append(rank(a))").replace("i=best['layer'];out","i=best['layer'];assert i==1+max(range(64),key=lambda j:recalc[j]);out")
exec(code,vars(fit))
for method in sys.argv[3:]:
 print('START',method,flush=True)
 fit.finish(method)
 torch.cuda.empty_cache()
 print('ACCEPTED',method,flush=True)
