import json, hashlib, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(sys.argv[1])
cfg=json.loads((r.parent/'config.json').read_bytes())
domains=['Logic','Factuality','Science','Math','Multi-hop']
names=['Logic','Fact','Science','Math','Multi-hop']
fig,axs=plt.subplots(1,2,figsize=(11,4.65))
idx={}
for d,name,color,marker in zip(domains,names,['#2558A7','#13856D','#D66B14','#8F3C89','#485569'],'os^DP'):
 f=r/(d+'.json')
 data=json.loads(f.read_bytes())
 assert data['domain']==d and data['sha']==cfg['pins'][d]['val_prediction_sha256']
 assert data['max_reconstruction_error']<3e-6
 rows=np.array(data['rows'])
 assert np.isfinite(rows).all() and rows.shape[1]==19
 assert np.allclose(rows[:,15],(rows[:,8]-rows[:,9])/2,atol=3e-8)
 assert np.allclose(rows[:,7],rows[:,17]-rows[:,18],atol=3e-8)
 assert (abs(rows[:,15])<=rows[:,10]+1e-7).all()
 assert ((rows[:,12:15]>=0)&(rows[:,12:15]<=1)).all()
 x=rows[rows[:,0]==2]
 assert list(x[:,1])==[0,1,2] and (x[:,2:5]==x[0,2:5]).all()
 assert np.allclose(x[:,11],x[0,7]) and x[0,8]==1 and x[0,9]==-1
 for ax,col in zip(axs,[15,7]):
  ax.plot(range(3),100*x[:,col],color=color,marker=marker,ms=6,lw=2,label=name)
 idx[d]=dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),positions=data['n'],trajectories=data['trajectories'])
for ax,title,lim in zip(axs,['a   Effect of prior state on the same path','b   Observed gap between groups'],[(-70,109),(0,16)]):
 ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=12)
 ax.spines[['top','right','left']].set_visible(False)
 ax.set_xticks(range(3),['Boundary','+1 step','+2 steps'])
 ax.set_ylim(*lim)
 ax.grid(axis='y',color='#dde2ea')
 ax.set_axisbelow(True)
 ax.axhline(0,color='#657689',lw=1)
 ax.tick_params(length=0,pad=6)
 ax.set_ylabel('Prefix probability difference (pp)')
fig.subplots_adjust(bottom=.22,top=.86,wspace=.32,left=.08,right=.97)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,borderaxespad=1)
fig.savefig(r/'retention.png',dpi=210)
(r/'index.json').write_text(json.dumps(dict(report='README.md',split='VAL',domains=idx,columns='cohort k overlap nU nR stable eligible gap oracle opposite abs_effect anchor_gap auc oracle_auc one_minus_rho_auc effect negative_fraction meanU meanR'.split()),indent=2))
print('Verified all domains')
