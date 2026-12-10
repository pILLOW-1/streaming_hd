"""Fit the two arms independently while retaining the same immutable feature tensors."""
import os
import sys
from pathlib import Path

import torch
import worker
from feature_inputs import Inputs

def main(domain,layer):
    arms=[a for a in ('SourceCosine','SourceOnly') if not (worker.ROOT/domain/a/f'layer_{layer:02d}'/'DONE.json').is_file()]
    if not arms:
        return
    inputs=Inputs(domain,layer,['train','val'])
    for arm in arms:
        worker.ARM=os.environ['CANDIDATE_ARM']=arm
        worker.fit(domain,layer,inputs)
        torch.cuda.empty_cache()

if __name__=='__main__':
    main(sys.argv[2],int(sys.argv[3]))
