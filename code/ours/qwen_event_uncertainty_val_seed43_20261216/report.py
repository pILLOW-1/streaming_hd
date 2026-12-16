from pathlib import Path
import sys
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from aggregate import bins
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
out=p/'result';out.mkdir(exist_ok=True)
saved=json.loads((out/'index.json').read_text()) if (out/'index.json').exists() else {}
domains=dict(Logic=200,Factuality=203,Science=218,Math=200,**{'Multi-hop':232})
data={}
for l in [1,3,20,31,57]:
 x=np.arange(l,dtype=float)[:,None];assert np.allclose(bins(x).mean(),x.mean())
for d,n in domains.items():
 f=p/(d+'.summary.json')
 if not f.exists() and d not in saved:continue
 a=json.loads(f.read_text()) if f.exists() else saved[d]
 assert a['domain']==d and a['n']==n
 for j in ['correction','reentry']:
  b=a[j];assert all(0<t<=min(n,k) for t,k in zip(b['trajectories'],b['n']))
  for h in (['H'] if d in ['Logic','Factuality'] else ['H','S']):
   z=b[h];assert all(0<=x<=1 for x in z['auc'])
   for k in ['event','control']:
    v=np.array(z[k]);assert len(v)==44 and min(v[:42])>=0
    np.testing.assert_allclose(v[[40,42,43]],[v[20:40].mean(),v[20:24].mean()-v[16:20].mean(),v[20:24].mean()-v[36:40].mean()],atol=3e-6)
   print(d,j,h,'AUROC',np.round(np.array(z['auc'])*100,2),'adjusted',z['adjusted'][0],np.array(z['adjusted_ci'])[:,0])
 data[d]=a
(out/'index.json').write_text(json.dumps(data,indent=2))
text=(p/'README.md').read_text().split('Status:')[0]+'Status: VAL diagnostics only. Blank cells indicate unavailable or pending measurements. No detector was trained.\n\n'
text+='The L64 output at token i−1 predicts token i. Missing first-token predictions exclude affected pairs. Each eligible position has equal weight. Events are positive. AUROC (%) uses the raw score without flipping. Prior duration is used only for adjustment. Adjusted differences are OLS event coefficients controlling log prior run length, log retained position and log current token count. Intervals resample trajectories 1,000 times and are pointwise. Logic and Fact have token hashes only. Their entropy uses the pinned output weights without target-ID alignment verification. Fact offsets were checked by reconstruction because the legacy receipt lacks the offset digest.\n\n'
for h,title in [('H','Entropy'),('S','Surprisal')]:
 ds=[d for d in data if h in data[d]['correction']]
 if not ds:continue
 fig,axs=plt.subplots(2,len(ds),figsize=(3.6*len(ds)+1,5.1),squeeze=False,sharex=True,sharey='row')
 text+='## '+title+'\n\n'
 for row,(j,b) in enumerate([('correction','Correction vs persistence'),('reentry','Re-entry vs continued recovery')]):
  text+='### '+b+'\n\n| Score | Logic | Fact | Science | Math | Multi-hop |\n|---|---:|---:|---:|---:|---:|\n'
  for k,key in enumerate(['Mean','SD','Boundary change','Start minus end']):
   text+='| '+key+' | '+' | '.join('%.2f'%(data[d][j][h]['auc'][k]*100) if d in ds else '' for d in domains)+' |\n'
  text+='\n'
  for col,d in enumerate(ds):
   ax=axs[row,col];z=data[d][j][h];x=np.arange(40)/20-0.975
   y=np.subtract(z['event'][:40],z['control'][:40]);lo,hi=np.array(z['difference_ci'])[:,:40]
   ax.axhline(0,color='#666',lw=.8);ax.axvline(0,color='#969696',ls='--',lw=.8)
   for sl in (slice(0,20),slice(20,None)):
    ax.plot(x[sl],y[sl],color='#146385',lw=1.6);ax.fill_between(x[sl],lo[sl],hi[sl],color='#146385',alpha=.16,lw=0)
   ax.spines[['top','right']].set_visible(False)
   if not row:ax.set_title('Fact' if d=='Factuality' else d,weight='bold')
   if not col:ax.set_ylabel(j.capitalize()+'\nΔ '+title.lower()+' (nats)')
   ax.set_xticks([-.5,.5],['Previous','Current'])
 fig.tight_layout();fig.savefig(out/(h+'.png'),dpi=190);plt.close(fig)
 text+='Event minus control by within-step position, with pointwise 95% intervals.\n\n!['+title+'](result/'+h+'.png)\n\n'
paired=p/'Science.paired.json'
if paired.exists():
 import shutil
 shutil.copyfile(paired,out/paired.name)
if (out/paired.name).exists():
 text+='## Science within-trajectory sensitivity check\n\nEach trajectory with both classes contributes one AUROC. Intervals use 2,000 trajectory resamples. This follow-up was chosen after inspecting pooled VAL results.\n\n| Event | Trajectories | Entropy AUROC (%) | Surprisal AUROC (%) |\n|---|---:|---:|---:|\n'
 for k,v in json.loads((out/paired.name).read_text()).items():
  text+='| '+k+' | '+str(v['paired_trajectories'])+' | '+' | '.join('%.2f [%.2f, %.2f]'%(100*x,100*l,100*u) for x,l,u in zip(v['mean_auc'],*v['ci']))+' |\n'
(p/'README.md').write_text(text)

