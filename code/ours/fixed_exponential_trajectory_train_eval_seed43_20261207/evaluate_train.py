"""TRAIN-only evaluation of accepted frozen heads; no fit/VAL/TEST entry point."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', required=True)
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--domain', required=True, choices=['Logic', 'Factuality', 'Science'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--manifest', default=str(Path(__file__).with_name('config.json')))
    args = parser.parse_args()
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    torch.set_num_threads(2)
    expected = json.loads(Path(args.manifest).read_text())['domains'][args.domain]
    root = Path(args.run_root) / args.domain / 'FixedExponentialTrajectoryBatch'
    leaf = root / ('layer_%02d' % expected['layer'])
    checkpoint = leaf / 'best.pt'
    assert sha(checkpoint) == expected['checkpoint_sha256'], 'Wrong selected checkpoint'
    done = json.loads((leaf / 'DONE.json').read_text())
    assert (done['layer'], done['epoch']) == (expected['layer'], expected['epoch'])
    out = Path(args.output)
    assert not out.exists(), 'Preserve prior evaluation; inspect before retry'
    out.mkdir(parents=True)
    spec = importlib.util.spec_from_file_location('frozen_train_reference', args.worker)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert sha(args.worker) == 'b119a4870c2f3439035aca5aea426184aba959446ff808c596c6db474e2ea78b'
    # Only placement changes: the unchanged loader requests TRAIN alone. Its final
    # tensor.cuda() placement is suppressed inside this isolated CPU process.
    with patch.object(torch.Tensor, 'cuda', lambda tensor, *a, **kw: tensor):
        inputs = worker.Inputs(args.domain, expected['layer'], ['train'])
    assert set(inputs.data) == {'train'} and set(inputs.values) == {'train'}
    data = inputs.data['train']
    e, c = inputs.values['train']
    assert e.device.type == c.device.type == 'cpu'
    net = worker.model().cpu()
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    net.eval()
    probability = []
    with torch.inference_mode():
        for begin in range(0, len(data.y), 2048):
            p = net(torch.cat([e[begin:begin + 2048], c[begin:begin + 2048]], 1)).exp()
            assert torch.isfinite(p).all()
            probability.append(p.numpy())
    p = np.concatenate(probability)
    assert p.shape == (len(data.y), 3)
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6, rtol=0)
    y, prefix_label = np.asarray(data.y), np.asarray(data.c)
    assert np.isin(y, [0, 1]).all() and np.isin(prefix_label, [0, 1]).all()
    assert np.all(y <= prefix_label)
    # Tuple-valued position IDs are serialized explicitly without pickle.
    keys = np.asarray([json.dumps(np.asarray(k).tolist(), ensure_ascii=False) for k in data.keys])
    assert len(set(keys.tolist())) == len(keys)
    prediction = out / 'train_predictions.npz'
    np.savez_compressed(prediction, position_id=keys, y=y, c=prefix_label, probability=p)
    # Metrics are recomputed after loading the saved predictions, not a second pass.
    with np.load(prediction, allow_pickle=False) as saved:
        assert np.array_equal(saved['position_id'], keys)
        assert np.array_equal(saved['y'], y) and np.array_equal(saved['c'], prefix_label)
        metrics = {
            'step': float(roc_auc_score(saved['y'], saved['probability'][:, 0])),
            'prefix': float(roc_auc_score(saved['c'], saved['probability'][:, :2].sum(1))),
        }
    assert sha(checkpoint) == expected['checkpoint_sha256']
    receipt = dict(status='TRAIN_SAVED_PREDICTIONS_VERIFIED', domain=args.domain,
                   split='train', layer=expected['layer'], epoch=expected['epoch'],
                   AUROC=metrics, positions=len(y), checkpoint_sha256=sha(checkpoint),
                   prediction_sha256=sha(prediction), worker_sha256=sha(args.worker),
                   split_sha256=sha(Path(args.worker).parent / 'SPLIT.json'),
                   feature_proof=inputs.proof, device='CPU_FP32', training_updates=0,
                   VAL_inference=0, TEST_inference=0, new_backbone_forward=0)
    (out / 'TRAIN_AUROC.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ['status', 'domain', 'AUROC', 'positions']}))


if __name__ == '__main__':
    main()
