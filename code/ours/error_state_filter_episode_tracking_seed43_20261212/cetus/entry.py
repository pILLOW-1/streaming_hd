from pathlib import Path
import os,sys,hashlib,json,subprocess
if sys.argv[1]=='gate':
 import numpy as np,torch
 from sklearn.metrics import roc_auc_score
 import episode as e
 i,j,y=e.pairs((None,[4,3],None,np.array([1,1,0,1,0,1,1],bool),None,None))
 assert list(i)==[0,0,0,5] and list(j)==[1,2,3,6] and list(y)==[1,0,0,1]
 x=torch.randn(7,5120)
 for arm in 'ABCD':
    h=e.Head(arm)
    loss=h(x,e.tensor(i),e.tensor(j),e.tensor(j-i)).mean()
    loss.backward()
    assert torch.isfinite(loss)
 print('PASS CPU entry and synthetic pairs',flush=True)
 sys.exit(7)
import episode as e
e.run(sys.argv[1])
