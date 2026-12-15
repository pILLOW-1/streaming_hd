from fit import *
import fit
fit.root=Path('/tmp/paper3')/dom
fit.root.mkdir(parents=True,exist_ok=True)
slot=int(tag[0])
m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
import feature_inputs as fi
import tempfile,shutil,inspect
from concurrent.futures import ThreadPoolExecutor
def read_bf(path,offset,shape,layer,length):
 assert 1<=layer<=shape[0] and 0<length<=shape[1] and shape[2]==5120
 with Path(path).open('rb',buffering=0) as f:
  f.seek(offset+(layer-1)*shape[1]*10240)
  x=np.fromfile(f,dtype='<u2',count=length*5120)
  assert x.size==length*5120
  return x.reshape(-1,5120)
def directpool(data,spans,origin,methods):
 assert all(0<=a-origin<b-origin<=len(data)for a,b in spans)
 z=torch.from_numpy(np.concatenate([data[a-origin:b-origin]for a,b in spans])).view(torch.bfloat16)
 assert torch.isfinite(z).all()
 return z,[b-a for a,b in spans]
fi.read_bf=read_bf;fi.pools=directpool
exec(inspect.getsource(fi.science_pools).replace('from direct_io import read_visible','read_visible=read_bf').replace('max_workers=2','max_workers=6').replace('len(records), 4','len(records), 18').replace('start+4','start+18'),vars(fi))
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
assert deadline==1797390109
need={0:9,3:19}
while len(list((fit.root/'RSP').glob('*/DONE.json')))<16 or len(list((Path('/tmp/paper3/Logic/ReProbe')).glob('*/DONE.json')))<need[slot] or len(list((fit.root/'ReProbe').glob('*/DONE.json')))<{0:3,3:2}[slot]:
 if time.time()>deadline-260:sys.exit()
 time.sleep(5)
for i in range(slot+1,65,4):
 if time.time()>deadline-175:break
 todo=[k for k in ['RSP','InternalMonologue','ReProbe'] if not (root/k/str(i)/'DONE.json').exists() and not (fit.root/k/str(i)/'DONE.json').exists()]
 if not todo:continue
 src=fit.root/f'claim{i}/source.json'
 if not src.is_file() or 'last_token' not in src.read_text() or 'RSP' in todo:continue
 while shutil.disk_usage('/tmp').free<45400000000:
  if time.time()>deadline-240:sys.exit()
  time.sleep(3)
 try:(fit.root/f'continue{i}').mkdir()
 except FileExistsError:continue
 status(i=i,k='read')
 x=Stream(i);save(fit.root/f'continue{i}/source.json',x.proof)
 tr=x.packs['train'];va=x.packs['val']
 if slot and time.time()>1797378000 and torch.cuda.mem_get_info()[0]>29800000000 and len(list((fit.root/'RSP').glob('*/DONE.json')))==16:
  tr.z=tr.z.cuda()
 for k in todo:
  fit.fit(k,i,tr,va);gc.collect();torch.cuda.empty_cache()
 del x,tr,va
 gc.collect();torch.cuda.empty_cache()
