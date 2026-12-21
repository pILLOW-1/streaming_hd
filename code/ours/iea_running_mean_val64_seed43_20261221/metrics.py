"""Float64 saved-prediction metrics and strict VAL-only threshold selection."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve

def rank_auc(y,score):
    y=np.asarray(y,dtype=np.int8);score=np.asarray(score,dtype=np.float64)
    assert len(y)==len(score)>0 and np.isfinite(score).all() and np.all((score>=0)&(score<=1))
    positives=int(y.sum());negatives=len(y)-positives;assert positives and negatives,'Undefined AUC'
    order=np.argsort(score,kind='stable');v=score[order];target=y[order]
    ends=np.r_[np.flatnonzero(v[1:]!=v[:-1])+1,len(v)];start=0;total=0.
    for end in ends:
        total+=float(target[start:end].sum())*(start+1+end)/2;start=end
    return (total-positives*(positives+1)/2)/(positives*negatives)

def metrics(y,score):
    y=np.asarray(y,dtype=np.int8);score=np.asarray(score,dtype=np.float64)
    auc=rank_auc(y,score);assert abs(auc-float(roc_auc_score(y,score)))<1e-12
    clipped=np.clip(score,1e-15,1-1e-15);fpr,tpr,_=roc_curve(y,score,drop_intermediate=False)
    return dict(AUROC=float(auc),AP=float(average_precision_score(y,score)),BCE=float(-(y*np.log(clipped)+(1-y)*np.log1p(-clipped)).mean()),TPR_at_1pct_FPR=float(tpr[fpr<=.01].max()))

def threshold(y,score):
    y=np.asarray(y,dtype=np.int8);score=np.asarray(score,dtype=np.float64);assert 0<y.sum()<len(y)
    order=np.argsort(-score,kind='stable');v=score[order];z=y[order];end=np.r_[np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
    count=np.r_[0,end];tp=np.r_[0,np.cumsum(z,dtype=np.int64)[end-1]]
    thresholds=np.r_[v[end-1],np.nextafter(v[-1],-np.inf)]
    assert len(count)==len(thresholds)
    precision=np.divide(tp,count,out=np.zeros_like(tp,dtype=float),where=count>0)
    f1=2*tp/(count+y.sum());best=max(range(len(count)),key=lambda i:(f1[i],precision[i],thresholds[i]))
    t=float(thresholds[best]);pred=score>t;assert int((pred & (y==1)).sum())==tp[best]
    return dict(value=t,comparison='score > threshold',VAL_F1=float(f1[best]),VAL_precision=float(precision[best]),tie='precision then largest threshold')

def operating(y,score,t):
    y=np.asarray(y,bool);pred=np.asarray(score)>t;tp=int((y&pred).sum());fp=int((~y&pred).sum());tn=int((~y&~pred).sum());fn=int((y&~pred).sum())
    return dict(TP=tp,FP=fp,TN=tn,FN=fn,ACC=(tp+tn)/len(y),F1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),FPR=fp/max(1,fp+tn),threshold=t)
