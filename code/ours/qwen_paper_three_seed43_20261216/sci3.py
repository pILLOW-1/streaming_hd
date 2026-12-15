from fit import *
import fit
fit.root=Path('/tmp/paper3')/dom
fit.root.mkdir(parents=True,exist_ok=True)
slot=int(tag[0])
m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
import feature_inputs as fi
import tempfile
class Stream:
 def __init__(self,layer):
  assert m.sha(HERE/'SPLIT.json')==m.rd(HERE/'config.json')['split_sha256']
  rec=[];index={};self.packs={}
  for part in ['train','val']:
   a=Pack.__new__(Pack);self.packs[part]=a;a.d=m.Dataset(dom,part)
   ns=[]
   for row in a.d.records:
    sid=row['sample_id'];ids=row['retained_original_step_ids']
    assert sid not in index
    index[sid]=(a,len(ns),ids);rec.append(row)
    ns.append([y-x for x,y in fi.select_retained(row['all_spans'],ids)])
   a.tr=np.r_[0,np.cumsum(list(map(len,ns)))];a.lens=np.concatenate(ns);a.end=np.r_[0,np.cumsum(a.lens)]
   assert len(a.lens)==len(a.d.y)
   fd,path=tempfile.mkstemp(dir='/tmp');os.close(fd)
   a.z=torch.from_file(path,shared=True,size=int(a.end[-1])*5120,dtype=torch.bfloat16).view(-1,5120);os.unlink(path)
   print('TOKENS',part,len(a.z),flush=True)
  def put(sid,ids,val):
   a,j,ref=index.pop(sid);z,ns=val
   assert ids==ref and np.array_equal(ns,a.lens[a.tr[j]:a.tr[j+1]])
   a.z[a.end[a.tr[j]]:a.end[a.tr[j+1]]].copy_(z)
  self.proof=fi.science_pools(layer,rec,put);assert not index
  for a in self.packs.values():a.b=a.z[a.end[1:]-1].cuda()
for i in range(slot+1,65,4):
 if time.time()>deadline-175:break
 todo=[k for k in ['RSP','InternalMonologue','ReProbe'] if not (root/k/str(i)/'DONE.json').exists() and not (fit.root/k/str(i)/'DONE.json').exists()]
 if not todo:continue
 try:(fit.root/f'claim{i}').mkdir()
 except FileExistsError:continue
 status(i=i,k='read')
 x=Stream(i);save(fit.root/f'claim{i}/source.json',x.proof)
 tr=x.packs['train'];va=x.packs['val']
 for k in todo:
  fit.fit(k,i,tr,va);gc.collect();torch.cuda.empty_cache()
 del x,tr,va
 gc.collect();torch.cuda.empty_cache()
