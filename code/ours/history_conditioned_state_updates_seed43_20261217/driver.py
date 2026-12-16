import subprocess,os,sys
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
slot=sys.argv[1]
dom=['Science','Logic','Factuality'][int(slot)]
def run(*a):subprocess.run([sys.executable,'-u',*a],env=env,check=True)
run('-c','import events;events.gate()')
if dom=='Science':run('source_cache.py',slot)
run('train.py',dom,'fit')
run('train.py',dom,'finish')
print('DRAINED')
