"""Small deterministic checks for the conditional mixture and selection objective."""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from select_gain import inherited_probability, score_bundle, select


def main():
    m = {"a":np.array([[1.,0.,0.],[0.,0.,1.],[.2,.3,.5]]),
         "b":np.array([[.1,.8,.1],[.1,.9,0.],[.2,0.,.8]])}
    b = {"step_members":["a"],"prefix_members":["b"]}
    q,p = score_bundle(b,m)
    np.testing.assert_allclose(q,[1,0,.2])
    np.testing.assert_allclose(p,[1,1,.2])
    assert inherited_probability(m["a"])[0] == 0
    b["prefix_members"]=["a"]
    q,p = score_bundle(b,m)
    np.testing.assert_array_equal(p,m["a"][:,:2].sum(axis=1))

    rnd=np.random.default_rng(4)
    keys=np.arange(140)
    y=rnd.binomial(1,.2,len(keys))
    c=np.maximum(y,rnd.binomial(1,.5,len(keys)))
    bank={}
    for layer in range(1,13):
        p=rnd.dirichlet([2,3,4],size=len(keys))
        pred=p[:,0],p[:,:2].sum(axis=1)
        truth=y,c
        a=[roc_auc_score(t,v) for t,v in zip(truth,pred)]
        stats=dict(step_AUROC=a[0],prefix_AUROC=a[1],mean_AUROC=np.mean(a),
                   mean_AP=np.mean([average_precision_score(t,v) for t,v in zip(truth,pred)]),
                   mean_BCE=np.mean([log_loss(t,v) for t,v in zip(truth,pred)]))
        bank[f"base/{layer}"]=({"layer":layer,"metrics":stats},p)
    sel,rows,ref=select({"base":bank},(keys,y,c))
    assert sel["min_gain"]>=-1e-12
    q,p=score_bundle(sel,{k:v[1] for k,v in bank.items()})
    assert (p>=q).all() and (p<=1).all()
    np.testing.assert_allclose([roc_auc_score(y,q),roc_auc_score(c,p)],
                               [sel["step_AUROC"],sel["prefix_AUROC"]])
    print(f"Verified probability reconstruction, {len(rows)} candidate selections and singleton {ref}.")

if __name__=="__main__":
    main()
