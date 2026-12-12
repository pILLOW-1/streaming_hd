import os, sys, time, json, hashlib
from pathlib import Path
import numpy as np
import torch
from feature_inputs import m, HERE, Inputs
D=['Logic','Factuality','Science']
R=Path('/workspace/qwen_relation/results')/HERE.name
L=Path('/tmp')/HERE.name
L.mkdir(exist_ok=True)

def init():
    m.setup()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    assert m.sha(HERE/'SPLIT.json')==m.rd(HERE/'config.json')['split_sha256']
