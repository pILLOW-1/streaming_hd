import sys,base64,json
from pathlib import Path
sys.path.insert(0,'workspaces/streaming_hd/ours/causal_token_encoder_seed43_20261206');import control as c
text=(c.LOCAL/'controller_io4.py').read_text()
first=text.index('def inactive_file():');last=text.index('class AdoptedProcess:',first)
replacement='''def inactive_file():
    for p in [Path('/sys/fs/cgroup/memory.stat'),Path('/sys/fs/cgroup/memory/memory.stat')]:
        if not p.exists():continue
        d={line.split()[0]:int(line.split()[1]) for line in p.read_text().splitlines()}
        value=lambda name:d.get('total_'+name,d.get(name,0))
        clean=value('active_file')+value('inactive_file')-value('mapped_file')-value('dirty')-value('writeback')-value('file_dirty')-value('file_writeback')
        return max(0,clean)
    return 0
'''
text=text[:first]+replacement+text[last:]
text=text.replace("min(available,int(v1.read_text())-int(u1.read_text()))","min(available,int(v1.read_text())-int(u1.read_text())+inactive_file())")
compile(text,'controller_cache_v3.py','exec');(c.LOCAL/'controller_cache_v3.py').write_text(text)
blob=base64.b64encode(text.encode()).decode();c.command(0,"from pathlib import Path;import base64;Path("+repr(c.REMOTE+'/controller_cache_v3.py')+").write_bytes(base64.b64decode("+repr(blob)+"))")
for slot in range(4):
 code=f'''import os,signal,time,json,subprocess
from pathlib import Path
r=Path({c.RUN!r});s=Path({c.REMOTE!r});slot={slot};found=[]
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:a=[x for x in (p/'cmdline').read_bytes().decode().split(chr(0)) if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if a[-2:]==[str(s/'controller_io4.py'),str(slot)]:found.append(int(p.name))
assert len(found)==1,found
oldpid=found[0];os.kill(oldpid,signal.SIGSTOP);fits=[]
for pid in map(int,(Path('/proc')/str(oldpid)/'task'/str(oldpid)/'children').read_text().split()):
 try:a=[x for x in (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split(chr(0)) if x]
 except FileNotFoundError:continue
 if len(a)>=4 and a[-3]=='fit' and a[-4] in [str(s/'worker.py'),str(s/'worker_io4.py')]:fits.append(dict(pid=pid,domain=a[-2],layer=int(a[-1])))
# Previously adopted fits are no longer direct children. Preserve them as well.
old_live=json.loads((r/'control'/('LIVE_'+str(slot)+'.json')).read_text())
for row in old_live['fits']:
 p=Path('/proc')/str(row['pid'])/'cmdline'
 if p.exists() and row['pid'] not in [x['pid'] for x in fits]:
  a=[x for x in p.read_bytes().decode().split(chr(0)) if x]
  if len(a)>=4 and a[-3]=='fit':fits.append(row)
for f in (r/'control').glob('claim_*.json'):
 z=json.loads(f.read_text())
 if z.get('pid')!=oldpid:continue
 leaf=r/z['domain']/'CausalTokenEncoder64L1'/('layer_%02d'%z['layer']);exitfile=r/'control'/('EXIT_%s_%02d.json'%(z['domain'],z['layer']))
 if not (leaf/'DONE.json').exists() and not exitfile.exists() and not any(x['domain']==z['domain'] and x['layer']==z['layer'] for x in fits):f.rename(f.with_suffix('.cachev3_unstarted_retired.json'))
receipt=dict(slot=slot,old_controller=oldpid,fits=fits,time=time.time(),healthy_fits_untouched=True)
(r/'control'/('ADOPT_'+str(slot)+'.json')).write_text(json.dumps(receipt));os.kill(oldpid,signal.SIGTERM);os.kill(oldpid,signal.SIGCONT);time.sleep(.1)
p=subprocess.Popen(['/opt/causal_venv/bin/python','-u',str(s/'controller_cache_v3.py'),str(slot)],stdout=(r/'logs'/('controller_cache_v3_'+str(slot)+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True,env={{**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}})
receipt['new_controller']=p.pid;(r/'reports'/('CACHE_V3_ADOPTION_'+str(slot)+'.json')).write_text(json.dumps(receipt));print(json.dumps(receipt))
'''
 print(c.command(slot,code))
