"""Per-epoch VAL diagnostics computed from the same forward pass used for selection."""
import numpy as np
from sklearn.metrics import roc_auc_score


def masks(records):
    U, seen_before, accumulated, prior_count = [], [], [], []
    for row in records:
        y = np.asarray(row['step_hallucination'],dtype=bool)
        p = np.asarray(row['prefix_hallucination'],dtype=bool)
        prev = np.r_[False, p[:-1]]
        prior = np.cumsum(y)-y.astype(int)
        U.extend(prev & ~y)
        seen_before.extend(np.maximum.accumulate(prev))
        accumulated.extend(np.cumsum(y)>0)
        prior_count.extend(prior)
    return tuple(np.asarray(x) for x in (U,seen_before,accumulated,prior_count))


def auc(target, score, mask):
    y = target[mask]
    return {'auc':float(roc_auc_score(y,score[mask])) if np.unique(y).size==2 else None,
            'positive':int(y.sum()),'negative':int(len(y)-y.sum())}


def evaluate(prob, events, val, groups, gates):
    eligible, prior, ever, count = groups
    y,p = np.asarray(val.y),np.asarray(val.c)
    q, prefix = prob[:,0],prob[:,:2].sum(1)
    # Compare at identical numbers of previous Step errors, restricting to current Step=0.
    posneg, weighted, strata = 0, 0., {}
    for c in np.unique(count[(count>0)&(y==0)]):
        stat=auc(p,prefix,(count==c)&(y==0))
        pairs=stat['positive']*stat['negative']
        if pairs:
            weighted += pairs*stat['auc']
            posneg += pairs
        strata[str(int(c))]=stat
    return dict(gates=gates, address_correction=auc(1-p,events[:,4],eligible),
                modulated_correction=auc(1-p,events[:,2],eligible),
                unmodulated_correction=auc(1-p,events[:,5],eligible),
                state_within_accum=auc(p,prefix,ever),
                state_within_accum_no_new=auc(p,prefix,ever&(y==0)),
                state_matched_prior_error_count=dict(auc=weighted/posneg if posneg else None,comparable_pairs=posneg,strata=strata),
                step_A_post=auc(y,q,(y==1)|prior))
