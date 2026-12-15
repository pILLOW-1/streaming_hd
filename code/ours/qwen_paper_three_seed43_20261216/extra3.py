from fit import *
import fit
fit.root=Path('/tmp/paper3')/dom
fit.root.mkdir(parents=True,exist_ok=True)
slot=int(tag[0])
m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
import inspect,feature_inputs as fi
def raw_pool(visible,spans,origin,methods):
 a=np.concatenate([visible[x-origin:y-origin]for x,y in spans])
 assert np.isfinite(a).all()
 return torch.from_numpy(a.view(np.uint32).astype(np.uint32).__rshift__(16).astype(np.uint16)).view(torch.bfloat16),[y-x for x,y in spans]
fi.pools=raw_pool
for i in {1:[41,53],2:[45,57],3:[37,49,61]}[slot]:
 while torch.cuda.mem_get_info()[0]<13500000000:
  if time.time()>deadline-185:sys.exit()
  time.sleep(2)
 if time.time()>deadline-175:break
 todo=[k for k in ['RSP','InternalMonologue','ReProbe'] if not (root/k/str(i)/'DONE.json').exists() and not (fit.root/k/str(i)/'DONE.json').exists()]
 if not todo:continue
 try:(fit.root/f'claim{i}').mkdir()
 except FileExistsError:continue
 status(i=i,k='read')
 x=Inputs(dom,i,['train','val']);save(fit.root/f'claim{i}/source.json',x.proof)
 while torch.cuda.mem_get_info()[0]<12500000000:time.sleep(1)
 tr=Pack(x,'train');va=Pack(x,'val')
 for k in todo:
  fit.fit(k,i,tr,va);gc.collect();torch.cuda.empty_cache()
 del x,tr,va
 gc.collect();torch.cuda.empty_cache()
