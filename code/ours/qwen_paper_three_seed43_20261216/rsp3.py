from fit import *
import fit,feature_inputs as fi,source_cache as sc
from concurrent.futures import ThreadPoolExecutor
fit.root=Path('/tmp/paper3')/dom
slot=int(tag[0]);m.setup();torch.use_deterministic_algorithms(False);torch.set_num_threads(1)
assert m.sha(HERE/'SPLIT.json')==m.rd(HERE/'config.json')['split_sha256']
manifest=sc.BASE/'SCIENCE_MANIFEST.json'
pins={z['sample_id']:z for z in m.rd(manifest)['files']}
v=sc.get_cache(m.sha(manifest));close=m.rd(sc.BASE/'COPY_CLOSEOUT.json')
assert close['status']=='COMPLETE_SCIENCE_COPY_ACCEPTED_CPU_DELETED_PORT_CLOSED'
def one(row):
 sid=row['sample_id'];q=pins[sid];p=Path(close['destination'])/q['relative_path']
 st=p.stat();a=v[sid];b=a['verified']
 assert b['status']=='verified' and b['SHA256']==q['SHA256'] and [st.st_size,st.st_mtime_ns,st.st_ino]==b['signature'][:3]
 assert row['native_input_SHA256']==q['native_input_SHA256']
 spans=fi.select_retained(row['all_spans'],row['retained_original_step_ids'])
 with p.open('rb',buffering=0) as f:
  for _,end in spans:
   j=end-row['origin']-1
   assert 0<=j<q['shape'][1]
   f.seek(a['data_offset']+((i-1)*q['shape'][1]+j)*10240)
   h=f.read(10240);assert len(h)==10240
   yield h
def rowbytes(row):return b''.join(one(row))
def block(part):
 data=Pack.__new__(Pack);data.d=m.Dataset(dom,part)
 data.tr=np.r_[0,np.cumsum([len(x['retained_original_step_ids'])for x in data.d.records])]
 with ThreadPoolExecutor(max_workers=12) as ex:
  h=bytearray(b''.join(ex.map(rowbytes,data.d.records)))
 data.b=torch.frombuffer(h,dtype=torch.bfloat16).view(-1,5120).cuda()
 assert len(data.b)==data.tr[-1] and torch.isfinite(data.b).all()
 return data
for i in range(61+slot,0,-4):
 if time.time()>deadline-175:break
 try:(fit.root/f'claim{i}').mkdir()
 except FileExistsError:continue
 status(k='read',i=i)
 save(fit.root/f'claim{i}/source.json',dict(mode='last_token',manifest=m.sha(manifest)))
 tr=block('train');va=block('val')
 fit.fit('RSP',i,tr,va)
 del tr,va
 gc.collect();torch.cuda.empty_cache()
