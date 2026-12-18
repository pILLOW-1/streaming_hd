import sys,os,time,subprocess,fcntl,json
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path('/workspace/qwen_relation/results')/here.name
slot=int(sys.argv[1])
dom=['Science','Logic','Factuality'][slot]
layer=json.loads((here/'config.json').read_text())['layers'][dom]
out=root/dom/'TokenSelectiveMemory'
with (root/'control'/f'run_{dom}.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for script,args in [('worker_v4.py',['fit',dom,str(layer)]),('worker_v4.py',['finalize',dom]),('accept.py',[dom])]:
        if (out/'INDEPENDENT_ACCEPTANCE.json').is_file():break
        if time.time()>=json.loads((root/'BUDGET.json').read_text())['deadline']-120:break
        print(script,args,flush=True)
        subprocess.run([sys.executable,'-u',str(here/script),*args],check=True)
        if not (out/f'layer_{layer:02d}'/'DONE.json').is_file():break
