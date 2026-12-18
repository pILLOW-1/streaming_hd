import sys,subprocess,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from worker import ROOT
def run(d):
    with (ROOT/'logs'/(d+'.log')).open('ab') as f:
        subprocess.run([sys.executable,'-u','router.py',d],stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    tasks=__import__('json').loads(Path('slots.json').read_text())[int(sys.argv[1])]
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,tasks))
