from screen import *
import sys
r=Path(sys.argv[1])
out=r/'result'
cfg=json.loads((r/'config.json').read_bytes())
domains=['Logic','Factuality','Science','Math','Multi-hop']
# Compare the O(T) recurrence to explicit last-onset marginalization.
rng=np.random.default_rng(43)
for size in [1,2,6,30]:
    q=rng.uniform(.001,.9,size)
    p=q+(1-q)*rng.random(size)
    got=dict(revise(q,p,[np.arange(size)]))
    for t in range(size):
        z=0.
        for j in range(1,t):
            recent=logit(q[j])
            for v in q[j+1:t+1]:
                recent=.75*recent+.25*logit(v)
            z+=q[j]*np.prod(1-q[j+1:t])*(recent-logit(q[:j]).mean())
        value=logit(p[t])+.2*(1-q[t])*np.clip(z,-2,2)
        assert abs(got['Contrast'][t]-max(q[t],1/(1+np.exp(-value))))<1e-10
        short=dict(revise(q[:t+1],p[:t+1],[np.arange(t+1)]))
        assert all(abs(short[k][-1]-got[k][t])<1e-12 for k in short)
results={}
for domain in domains:
    x=json.loads((out/(domain+'.json')).read_bytes())
    ref=json.loads((r.parent/'state_pair_attribution_seed43_20261213'/'result'/(domain+'.json')).read_bytes())
    assert x['sha']==ref['sha']==cfg['pins'][domain]['val_prediction_sha256']
    assert x['n']==ref['count'] and x['groups']==ref['groups']
    tab=x['prefix']
    for k,b in [('WD',ref['control']),('Damp',ref['val']['Damp'])]:
        assert np.allclose(x['step']+tab[k][:3],b[:6],atol=1e-6,rtol=0)
    counts=ref['decomposition']
    frac=counts['New'][0]['pairs']/sum(a[0]['pairs'] for a in counts.values())
    diff={k:np.subtract(a,tab['WD']).tolist() for k,a in tab.items()}
    assert all(abs(b[2]-(1-frac)*b[3]-frac*b[4])<1e-7 for b in diff.values())
    results[domain]=dict(n=x['n'],trajectories=x['groups'],new_share=frac,delta=diff)
    print(domain,round(100*frac,2),round((1-frac)*diff['Combined'][3],3),round(frac*diff['Combined'][4],3))
rows=list(tab)
report=['# Qwen validation screen','','Frozen Step predictions. Changes from WD in percentage points on reused VAL. No TEST access or candidate selection.','','Each group uses the same retained positions as the archived state pair analysis. The old WD and Damp results agree within 0.000001 pp. Explicit onset enumeration and a causal prefix check passed on synthetic sequences.','','## Step AUROC change']
for col,title in enumerate(['Step AUROC change','Prefix AUROC change','Prefix pre change','Prefix post change','Prefix positive without new Step error vs recovered','New Step error vs recovered']):
    if col: report+=['','## '+title]
    report+=['','| Arm | '+' | '.join(domains)+' |','|---|'+'---:|'*5]
    for key in rows:
        report+=['| '+key+' | '+' | '.join('%+.3f'%(results[d]['delta'][key][col-1] if col else 0.) for d in domains)+' |']
report+=['','The combined adjustment helps new-error comparisons in all five domains. Most post pairs involve positives without a new Step error. Their ranking deteriorates in Math. Constant onset weights beat predicted onset weights on Logic. Score contrasts cannot establish what hidden-state contrasts encode.']
(out/'RESULTS.md').write_text('\n'.join(report)+'\n',encoding='utf8')
(out/'index.json').write_text(json.dumps(dict(status='VAL_ONLY',test=False,columns=['overall','pre','post','no_new_vs_recovered','new_vs_recovered'],domains=results),indent=2))
print(np.mean([results[d]['delta']['Combined'] for d in domains],axis=0))

