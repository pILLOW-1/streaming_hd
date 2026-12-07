"""Independent saved-only rank AUROC and original TRAIN label/order checks."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def auc(labels, scores):
    order = np.argsort(scores, kind='stable')
    values = scores[order]
    start = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    end = np.r_[start[1:], len(values)]
    ranks = np.repeat((start + 1 + end) / 2, end - start)
    positives = labels[order].astype(bool)
    n1 = int(positives.sum())
    n0 = len(labels) - n1
    assert n1 and n0
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


base = Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_train_eval_seed43_20261207')
run = Path('/workspace/qwen_relation/results/fixed_exponential_trajectory_train_eval_seed43_20261207')
worker = Path('/workspace/streaming_hd/ours/fixed_exponential_trajectory_batch_seed43_20261206/worker.py')
assert sha(worker.parent/'SPLIT.json') == 'fe7281c09030c3f3c4cbc7b792a1b8a1dad0f5dafc68fc9a4bfb7c7a087c2124'
spec = importlib.util.spec_from_file_location('original_dataset_only', worker)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
results = {}
for domain in sys.argv[1:]:
    folder = run/domain
    receipt = json.loads((folder/'TRAIN_AUROC.json').read_text())
    assert receipt['status'] == 'TRAIN_SAVED_PREDICTIONS_VERIFIED'
    data = original.m.Dataset(domain, 'train')
    keys = np.asarray([json.dumps(np.asarray(k).tolist(),ensure_ascii=False) for k in data.keys])
    prediction = folder/'train_predictions.npz'
    assert sha(prediction) == receipt['prediction_sha256']
    with np.load(prediction, allow_pickle=False) as z:
        assert np.array_equal(z['position_id'],keys) and len(set(keys)) == len(keys)
        assert np.array_equal(z['y'],data.y) and np.array_equal(z['c'],data.c)
        p = z['probability']
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=2e-6)
        independent = {'step':auc(z['y'],p[:,0]),'prefix':auc(z['c'],p[:,:2].sum(1))}
    assert all(abs(independent[k]-receipt['AUROC'][k]) < 1e-12 for k in independent)
    checkpoint = Path('/workspace/qwen_relation/results/fixed_exponential_trajectory_batch_seed43_20261206')/domain/'FixedExponentialTrajectoryBatch'/('layer_%02d'%receipt['layer'])/'best.pt'
    assert sha(checkpoint) == receipt['checkpoint_sha256']
    receipt.update(status='INDEPENDENT_TRAIN_METRICS_ACCEPTED', independent_rank_AUROC=independent,
                   checks=dict(original_TRAIN_ID_label_order=True,unique_complete_positions=True,
                               exact_selected_checkpoint_unchanged=True,independent_rank_AUROC=True,
                               training_updates=0,new_VAL_inference=0,new_TEST_inference=0))
    (folder/'TRAIN_ACCEPTED.json').write_text(json.dumps(receipt,indent=2)+'\n')
    results[domain]=receipt
print(json.dumps(results))
