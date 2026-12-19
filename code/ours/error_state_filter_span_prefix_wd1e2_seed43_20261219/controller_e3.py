from pathlib import Path
import os,sys,subprocess,concurrent.futures
from worker_v4 import ROOT,ARM
src=Path(__file__).resolve().parent
def run(d):
    l=48 if d=="Logic" else 47
    dest=ROOT/d/ARM
    with (ROOT/'logs'/f'{d}_{l}.log').open('ab') as log:
        for args in [['cache_fit.py','fit',d,str(l),'0'],['worker_v4.py','finalize',d],['accept.py',d]]:
            if (ROOT/'STOP').exists() or (dest/'INDEPENDENT_ACCEPTANCE.json').exists():return
            if args[1]=='fit' and (dest/f'layer_{l:02d}'/'DONE.json').exists():continue
            subprocess.run([sys.executable,'-u',*args],cwd=src,env={**os.environ,'NUMPY_MADVISE_HUGEPAGE':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(2) as p:
    list(p.map(run,['Logic','Factuality']))
run('Science')
