from pathlib import Path
import hashlib,json
import numpy as np
here=Path(__file__).resolve().parent
base=Path('experiments/simple_streaming_framework_exploration/readout')
dst=base/here.name/'result'
dst.mkdir(exist_ok=True,parents=True)
pins=json.loads((here/'wd.json').read_text())
out={}
def losses(a,b):
    b=np.sort(b)
    return float((len(b)-.5*(b.searchsorted(a,'left')+b.searchsorted(a,'right'))).sum())
for d in ['Logic','Factuality','Science','Math','Multi-hop']:
    f=Path('tmp/claude_scratch/h3_preds')/(d+'.WD.val.npz') if d not in ['Math','Multi-hop'] else base/'state_pair_attribution_seed43_20261213/runtime/private'/(d+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pins[d]['val_prediction_sha256'],d
    with np.load(f,allow_pickle=False) as z:
        y,c=z['y'],z['c']
        assert np.isin(y,[0,1]).all() and np.isin(c,[0,1]).all() and (y<=c).all()
        assert len(np.unique(z['position_id']))==len(y)
        y,c=y.astype(bool),c.astype(bool)
        q,p=z['probability'][:,0],z['probability'][:,:2].sum(1)
        assert np.isfinite([q,p]).all() and (q<=p+1e-6).all()
    a,b=np.where(y)[0],np.where(~c)[0]
    both=0
    sq=sp=0.
    for block in np.array_split(a,(len(a)+63)//64):
        s=q[block,None]-q[b]
        r=p[block,None]-p[b]
        both+=int(((s<0)&(r<0)).sum())
        sq+=(s<0).sum()+.5*(s==0).sum()
        sp+=(r<0).sum()+.5*(r==0).sum()
    # Check joint inversions independently by sorting the negatives on Step.
    order=b[np.argsort(q[b])]
    assert both==sum(int((p[order[j:]]>p[i]).sum()) for i,j in zip(a,np.searchsorted(q[order],q[a],'right')))
    row=out[d]=dict(n11=len(a),n00=len(b),n01=int((c&~y).sum()),joint=both)
    for task,x,t,part in [('step',q,y,sq),('prefix',p,c,sp)]:
        total=int(t.sum())*int((~t).sum())
        miss=losses(x[t],x[~t])
        assert part==losses(x[a],x[b]) and both<=part<=miss
        auc=1-miss/total
        assert abs(auc-pins[d]['metrics'][task+'_AUROC'])<1e-6,(d,auc)
        row[task]=dict(auc=100*auc,joint_pp=100*both/total,share=100*both/miss,all_11_00_loss_pp=100*part/total,remaining_pp=100*(miss-part)/total)
    print(d,row,flush=True)
(dst/'index.json').write_text(json.dumps(out,indent=2)+'\n')
doc=(here/'README.md').read_text().split('Status:')[0]+'Status: verified on five domains. Independent replay waived by user instruction.\n'
for task in ['step','prefix']:
    doc+='\n## '+task.title()+' VAL\n\n| WD 0.01 | Logic | Fact | Science | Math | Multi-hop |\n|---|---:|---:|---:|---:|---:|\n'
    for label,key in [('AUROC (%)','auc'),('Both inverted (pp)','joint_pp'),('Share of all losses (%)','share'),('All 11 vs 00 losses (pp)','all_11_00_loss_pp'),('Remaining losses (pp)','remaining_pp')]:
        doc+='| '+label+' | '+' | '.join(f'{r[task][key]:.3f}' for r in out.values())+' |\n'
for dest in [here,dst,dst.parent]:
    (dest/'README.md').write_bytes(doc.encode())

