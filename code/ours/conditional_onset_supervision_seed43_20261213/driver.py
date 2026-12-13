import sys,subprocess,os
tasks=[subprocess.Popen([sys.executable,'-u','train.py',dom,'screen'],env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))for dom in ('Logic','Factuality')]
assert [t.wait()for t in tasks]==[0,0]
