import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from worker import *
from concurrent.futures import ThreadPoolExecutor
DEPTH={'Logic':49,'Factuality':53,'Science':32}
if __name__=='__main__':
    init()
    for d in reversed(D):
        cache(d,DEPTH[d])
