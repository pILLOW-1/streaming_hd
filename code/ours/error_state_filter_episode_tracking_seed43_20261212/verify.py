import numpy as np
from sklearn.metrics import roc_auc_score
def check(path):
 a=np.load(path,allow_pickle=False)
 j,t,y=a['j'],a['t'],a['target']
 c=a['c'].astype(bool)
 assert len(set(a['ids']))==len(c)
 groups=np.repeat(np.arange(len(a['lens'])),a['lens'])
 assert np.all(groups[j]==groups[t]) and np.all(j<t)
 onset=c & np.r_[True,(groups[1:]!=groups[:-1])|~c[:-1]]
 end=np.cumsum(~c)
 assert np.array_equal(y,end[j]==end[t]) and onset[j].all()
 assert len(j)==sum((np.cumsum(a['lens'])[groups[onset]]-np.flatnonzero(onset)-1))
 assert len(np.unique(j.astype('int64')*len(c)+t))==len(j)
 result={}
 order=np.argsort(t-j)
 bins=np.split(order,np.flatnonzero(np.diff((t-j)[order]))+1)
 for name in ('A','B','C','D','shuffle','online','C_online'):
    x=a[name]
    assert np.isfinite(x).all()
    num=den=0
    for g in bins:
        u=np.sort(x[g[y[g]]]);v=x[g[~y[g]]]
        num+=len(u)*len(v)-.5*(u.searchsorted(v,'left').sum()+u.searchsorted(v,'right').sum())
        den+=len(u)*len(v)
    result[name]=[float(100*roc_auc_score(y,x)),float(100*num/den)]
 assert abs(result['B'][1]-50)<1e-6
 assert np.all(groups[a['other']]!=groups[t])
 return result
