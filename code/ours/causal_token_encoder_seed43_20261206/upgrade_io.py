"""Create a versioned equivalent reader, preserving already-running fits."""
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root/'worker.py').read_text()
before=source.index('        for part,d in self.data.items():\n            for row in d.records:')
after=source.index('        self.arrays.clear();self.blocks.clear()',before)
block=source[before:after]
body=block[block.index("                sid=row['sample_id']"):block.index('            print(\'INPUT_READY\'')]
lines=body.splitlines()
body='\n'.join(line[4:] for line in lines)
body=body.replace("self.cache[sid]=(tensor,ends,labels);self.loaded_tokens+=length","return sid,(tensor,ends,labels),length")
replacement="        def load_row(row):\n"+body+'\n'
replacement+="        from concurrent.futures import ThreadPoolExecutor\n        clock=time.time()\n        with ThreadPoolExecutor(max_workers=4) as pool:\n            for part,d in self.data.items():\n                for sid,item,length in pool.map(load_row,d.records):\n                    self.cache[sid]=item;self.loaded_tokens+=length\n                print('INPUT_READY',domain,layer,part,len(d.records),'seconds',time.time()-clock,'tokens',self.loaded_tokens,flush=True)\n"
updated=source[:before]+replacement+source[after:]
compile(updated,'worker_io4.py','exec');(root/'worker_io4.py').write_text(updated)
controller=(root/'controller.py').read_text().replace('from worker import ROOT,HERE,ARM,rd,write,stopped','from worker_io4 import ROOT,HERE,ARM,rd,write,stopped')
controller=controller.replace("min(available,int(limit.read_text())-int(usage.read_text()))","min(available,int(limit.read_text())-int(usage.read_text())+inactive_file())")
insert="""def inactive_file():
    p=Path('/sys/fs/cgroup/memory.stat')
    if not p.exists():return 0
    d={line.split()[0]:int(line.split()[1]) for line in p.read_text().splitlines()}
    return d.get('inactive_file',0)
class AdoptedProcess:
    def __init__(self,pid):self.pid=pid;self.returncode=None
    def poll(self):
        p=Path('/proc')/str(self.pid)/'stat'
        if not p.exists() or p.read_text().split()[2]=='Z':self.returncode=0;return 0
        return None
    def wait(self,timeout):
        start=time.time()
        while self.poll() is None:
            if time.time()-start>=timeout:raise subprocess.TimeoutExpired('adopted',timeout)
            time.sleep(.5)
    def terminate(self):
        if self.poll() is None:os.kill(self.pid,15)
adopt=ROOT/'control'/('ADOPT_'+str(slot)+'.json')
if adopt.exists():
    for row in rd(adopt)['fits']:
        p=AdoptedProcess(row['pid'])
        if p.poll() is None:live.append(dict(process=p,row={'domain':row['domain'],'layer':row['layer']}))
"""
controller=controller.replace('def memfree():',insert+'\ndef memfree():')
controller=controller.replace("str(HERE/'worker.py'),'fit'","str(HERE/'worker_io4.py'),'fit'")
compile(controller,'controller_io4.py','exec');(root/'controller_io4.py').write_text(controller)
print('Equivalent bounded4-thread reader and cache-aware adopting controller syntax PASS')
