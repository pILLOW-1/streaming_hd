from fit import *
import fit
fit.root=Path('/tmp/paper3')/dom
fit.root.mkdir(parents=True,exist_ok=True)
slot=int(tag[0])
m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
for i in range(slot+1,65,4):
 if time.time()>deadline-175:break
 todo=[k for k in ['RSP','InternalMonologue','ReProbe'] if not (root/k/str(i)/'DONE.json').exists() and not (fit.root/k/str(i)/'DONE.json').exists()]
 if not todo:continue
 try:(fit.root/f'claim{i}').mkdir()
 except FileExistsError:continue
 status(i=i,k='read')
 x=Inputs(dom,i,['train','val']);save(fit.root/f'claim{i}/source.json',x.proof)
 tr=Pack(x,'train');va=Pack(x,'val')
 for k in todo:
  fit.fit(k,i,tr,va);gc.collect();torch.cuda.empty_cache()
 del x,tr,va
 gc.collect();torch.cuda.empty_cache()
