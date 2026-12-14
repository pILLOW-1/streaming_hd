from pathlib import Path
import hashlib,json,sys
import numpy as np
root=Path(sys.argv[1])
dst=root/'result'
ds=['Logic','Factuality','Science','Math','Multi-hop']
pins=json.loads(Path(__file__).with_name('wd.json').read_text())
gates=json.loads(Path(__file__).with_name('config.json').read_text())['pins']
index={}
def check(x,y):
    z=np.r_[x,y];order=np.argsort(z);_,ix,n=np.unique(z[order],return_index=True,return_counts=True)
    rank=np.empty(len(z));rank[order]=np.repeat(ix+(n+1)/2,n)
    return (rank[:len(x)].sum()-len(x)*(len(x)+1)/2)/len(x)/len(y)
for group,refs in [('wd',pins),('gate',gates)]:
 for d,pin in refs.items():
    f=dst/(group+'_'+d+'.json')
    v=json.loads(f.read_bytes())
    assert v['sha']==pin['val_prediction_sha256'] and v['domain']==d
    a=v['scores']
    assert abs(a['raw'][0]-pin['metrics']['prefix_AUROC'])<1e-6
    assert all(0<=x<=1 for row in a.values() for x in row)
    u,r,post=[v['counts'][k] for k in ('U','R','post')]
    assert all(x+y==z for x,y,z in zip(u,r,post))
    for s in a.values():
        assert abs((s[1]*(v['n']-post[0])+s[2]*r[0])/(v['n']-u[0])-s[0])<1e-9
    if group=='wd':
        src=Path('tmp/claude_scratch/h3_preds')/(d+'.WD.val.npz') if d in ds[:3] else root.parent/'state_pair_attribution_seed43_20261213/runtime/private'/(d+'.npz')
        with np.load(src,allow_pickle=False) as z:
            p=z['probability'][:,:2].sum(1);c=z['c'].astype(bool);ids=z['position_id'].astype(str)
        peak=p.copy();fix=p.copy();prev=None;neg=[];lost=0
        for i,(key,y,x) in enumerate(zip(ids,c,p)):
            name=key.rsplit(':',1)[0]
            if name!=prev:active=False
            if name!=prev or y!=c[i-1]:hit=None;best=x
            prev=name
            active=active or y
            if not active: continue
            if not y:neg.append(i)
            best=(max if y else min)(best,x);peak[i]=best
            if (x>=.5)==y:
                if hit is None:hit=x
            elif hit is not None:
                fix[i]=hit;lost+=1
        assert lost==post[2]
        for k,x in [('raw',p),('keep',peak),('repair',fix)]:
            assert abs(check(x[c],x[neg])-a[k][2])<1e-10
    else:
        assert v['alignment']==index['wd_'+d]['alignment']
    index[f.stem]=dict(**v,file_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
out=['# Qwen Prefix retention on VAL','', 'All eight input archives match the frozen VAL hashes and AUROCs. Matching domain pairs have identical ordered IDs and labels. The WD counts and post scores for Raw, Keep and Repair also pass a separate sequential implementation with tie-averaged ranks. No detector replay or TEST access.','']
for j,name in enumerate(['Overall','A_pre','A_post']):
 out+=['## '+name+' (%)','','| Configuration | '+' | '.join(ds)+' |','|---|'+'---:|'*5]
 for group in ['wd','gate']:
    for k in ['raw','keep','repair','boundary','mean','strongest','noise','noise_keep']:
        out.append('| '+group+' / '+k+' | '+' | '.join(f"{100*index[group+'_'+d]['scores'][k][j]:.2f}" if group+'_'+d in index else '' for d in ds)+' |')
 out+=['']
out+=['## Errors at a fixed threshold of 0.5','','Each position at or after the first positive counts once. Lost means a wrong prediction after at least one correct call in the same contiguous gold state. No hit yet includes wrong calls at run onset. These are position counts, not events.','','| Model | Domain | Positions | Wrong | Lost | No hit yet | Lost / wrong |','|---|---|---:|---:|---:|---:|---:|']
for k,v in index.items():
 n,b,l=v['counts']['post']
 out.append(f"| {k.split('_')[0]} | {v['domain']} | {n} | {b} | {l} | {b-l} | {100*l/b:.2f}% |")
out+=['','Keep and Repair both use true labels. Even random scores improve under Keep. Boundary, mean and strongest use true run boundaries but select scores without checking the state direction. Strongest retains the score farthest from 0.5 so far, breaking ties by recency. Changes also reflect different selected layers and epochs. No oracle score is an attainable gain estimate.']
(dst/'README.md').write_text('\n'.join(out)+'\n')
(dst/'index.json').write_text(json.dumps(index,indent=2)+'\n')
f=root/'README.md'
f.write_text(f.read_text().replace('Pending','[Complete, WD five domains and shared gate three domains](result/README.md)').replace('| Noise |','| Mean / strongest | Running mean or highest absolute distance from 0.5 within the current gold run |\n| Noise |') if 'Pending' in f.read_text() else f.read_text())
