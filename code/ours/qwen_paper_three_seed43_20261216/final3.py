import fit,sys,torch
fit.root=fit.R/'merged'/fit.dom
fit.m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
for method in sys.argv[3:]:
 print('START',method,flush=True)
 fit.finish(method)
 torch.cuda.empty_cache()
 print('ACCEPTED',method,flush=True)
