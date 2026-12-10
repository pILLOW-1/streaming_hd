"""Compute the prespecified diagnostics from the ordinary VAL predictions."""

import numpy as np
from sklearn.metrics import roc_auc_score


def _auc(target, score, eligible):
    y = target[eligible]
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    value = float(roc_auc_score(y, score[eligible])) if positives and negatives else None
    return {'auc': value, 'positives': positives, 'negatives': negatives}


def validation_diagnostics(records, y_step, y_prefix, q, p, rho):
    y, prefix, q, p, rho = [np.asarray(a) for a in (y_step, y_prefix, q, p, rho)]
    if y.ndim != 1 or any(a.shape != y.shape for a in (prefix, q, p, rho)):
        raise ValueError('Expected one aligned score or target per retained position')
    if any(not np.all(np.isfinite(a)) for a in (q, p, rho)):
        raise ValueError('VAL scores must be finite')
    prior_error = np.zeros(len(y), dtype=bool)
    prev_unresolved = np.zeros(len(y), dtype=bool)
    consecutive = np.zeros(len(y), dtype=bool)
    offset = 0
    for row in records:
        ids = np.asarray(row['retained_original_step_ids'])
        if not len(ids) or np.any(np.diff(ids) <= 0):
            raise ValueError('Expected ordered nonempty retained original step IDs')
        end = offset + len(ids)
        section = slice(offset, end)
        if not (np.array_equal(y[section], row['step_hallucination']) and
                np.array_equal(prefix[section], row['prefix_hallucination'])):
            raise ValueError('VAL targets differ from retained record order')
        prev_unresolved[offset + 1:end] = prefix[offset:end - 1] == 1
        prior_error[section] = np.logical_or.accumulate(prev_unresolved[section])
        consecutive[offset + 1:end] = np.diff(ids) == 1
        offset = end
    if offset != len(y):
        raise ValueError('VAL records do not cover the score array')
    eligible = prev_unresolved & (y == 0)
    return {
        'correction_previous_retained': _auc(1 - prefix, rho, eligible),
        'correction_previous_original_adjacent': _auc(1 - prefix, rho, eligible & consecutive),
        'prefix_A_pre': _auc(prefix, p, (prefix == 1) | ~prior_error),
        'prefix_A_post': _auc(prefix, p, (prefix == 1) | prior_error),
        'step_A_pre': _auc(y, q, (y == 1) | ~prior_error),
        'step_A_post': _auc(y, q, (y == 1) | prior_error),
    }
