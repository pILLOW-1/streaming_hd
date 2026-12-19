"""Batch retained trajectories for Step-only ReProbe."""
import fcntl
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

from feature_inputs import BASE, HERE, Inputs, m
from state_model import StateModel, marginal_bce

ROOT = Path('/workspace/qwen_relation/results') / HERE.name

BATCH = 256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.pending')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def snap(path, **values):
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def batches(records, order, start=0):
    cursor = start
    while cursor < len(order):
        begin = cursor
        retained = 0
        while cursor < len(order) and retained < BATCH:
            retained += len(records[order[cursor]]['retained_original_step_ids'])
            cursor += 1
        yield order[begin:cursor], cursor


from sklearn.metrics import average_precision_score
def stats_for(d,p):
 return dict(AUROC=float(roc_auc_score(d.y,p)),AP=float(average_precision_score(d.y,p)),BCE=float(log_loss(d.y,np.clip(p,1e-15,1-1e-15),labels=[0,1])))
def rank(v):return (v['AUROC'],v['AP'],-v['BCE'])
