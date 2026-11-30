"""Fixed-positive-pool history and N/U/R diagnostics from saved TEST scores."""
import json,sys
from pathlib import Path
import numpy as np
# Reuse only the independently written rank statistic, not the acceptance entry point.
source=(Path(__file__).parent/'accept_saved.py').read_text();namespace={}
exec(source[source.index('def auc('):source.index('def ap(')],{'np':np},namespace)
auc=namespace['auc'];root=Path(sys.argv[1]);out={}
def pair(s,pos,neg):
    if not pos.any()or not neg.any():return None
    return auc(np.r_[np.ones(pos.sum(),int),np.zeros(neg.sum(),int)],np.r_[s[pos],s[neg]])
for domain in (sys.argv[2:] or ['Logic','Factuality']):
    with np.load(root/domain/'SimpleStreaming/test.npz',allow_pickle=False)as z:
        y=z['y'].astype(bool);c=z['c'].astype(bool);h=z['prior'].astype(bool)
        n=y;u=~y&c;r=~y&~c;data={'history':'At least one earlier retained Prefix=1, current excluded; full positive pool fixed','states':{'N':int(n.sum()),'U':int(u.sum()),'R':int(r.sum())}}
        for level,label in [('step',y),('prefix',c)]:
            s=z[level];positive=label;negative=~label
            data[level]={'overall':pair(s,positive,negative),'A_pre':pair(s,positive,negative&~h),'A_post':pair(s,positive,negative&h),'positive_pool':int(positive.sum()),'negative_pre':int((negative&~h).sum()),'negative_post':int((negative&h).sum())}
        s=z['step'];count=int(((u|r)&h).sum());wu=float((u&h).sum()/count);ar=pair(s,n,r&h);au=pair(s,n,u&h)
        data['step']['decomposition']={'A_N_U_post_negative':au,'A_N_R_post_negative':ar,'w_U':wu,'w_R':1-wu}
        assert abs(wu*au+(1-wu)*ar-data['step']['A_post'])<1e-12
        s=z['prefix'];vn=float(n.sum()/c.sum());an=pair(s,n,r&h);au=pair(s,u,r&h)
        data['prefix']['decomposition']={'A_N_R_post_negative':an,'A_U_R_post_negative':au,'v_N':vn,'v_U':1-vn}
        assert abs(vn*an+(1-vn)*au-data['prefix']['A_post'])<1e-12
        out[domain]=data
p=root/('reports/HISTORY_STATE_DIAGNOSTICS.'+sys.argv[2]+'.json' if len(sys.argv)==3 else 'reports/HISTORY_STATE_DIAGNOSTICS.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
