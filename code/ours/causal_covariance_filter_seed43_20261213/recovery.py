from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
exec((root/'revision.py').read_text().split('def run(d):')[0])
for d in ['Math','Multi-hop']:
 f=root/(d+'.npz')
 with np.load(f) as z:
  y=z['y'].astype(bool);c=z['c'].astype(bool)
  q=z['probability'][:,0];p=z['probability'][:,:2].sum(1)
  ids=z['position_id'].astype(str).tolist()
 names=[a.rsplit(':',1)[0]for a in ids]
 idx=np.split(np.arange(len(ids)),np.flatnonzero(np.array(names[:-1])!=np.array(names[1:]))+1)
 info=json.loads((root/'moments.json').read_bytes())[d]
 v=apply(info['counts'],q.astype(float),p.astype(float),idx)['Prefix'][1]
 assert np.allclose(metrics(q,v,y,c,idx),(json.loads((root.parent.parent/'result'/(d+'.json')).read_bytes()))['val']['Prefix'],atol=1e-6)
 h=np.concatenate([np.maximum.accumulate(np.r_[False,c[i][:-1]]) for i in idx])
 prev=np.concatenate([np.r_[False,c[i][:-1]] for i in idx])
 neg=h&~c
 o={}
 for k,mask in [('newly_recovered',neg&prev),('still_recovered',neg&~prev),('unresolved_no_new_error',c&~y),('new_error',y)]:
  row={'n':int(mask.sum()),'score_shift':float((v-p)[mask].mean())}
  if k.endswith('recovered'):
   def auc(s):
    a,b=pair(s[c],s[mask]);return float(100*a/b)
   row.update(auc_change=auc(v)-auc(p),post_contribution=(auc(v)-auc(p))*int(mask.sum())/int(neg.sum()))
  o[k]=row
 print(d,o)
 write(root.parent.parent/'result'/(d+'.recovery.json'),o)

