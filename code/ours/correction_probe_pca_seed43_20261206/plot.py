"""Numeric-only PCA versus fixed raw probe curve plots."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent;WS=next(p for p in S.parents if (p/'MEMORY.md').exists());E=WS/'experiments/simple_streaming_framework_exploration/readout'/S.name;O=E/'result';F=O/'figures';F.mkdir(exist_ok=True)
raw=E.parent/'correction_probe_iteration_curves_seed43_20261206/result';report=json.loads((O/'reports/INDEPENDENT_ACCEPTANCE.json').read_text());rows=[]
lookup={}
for r in report['tasks']:
 t=r['task'];pts=json.loads((O/r['curve_path']).read_text())['points'];lookup[t['domain'],t['kind'],t['dim']]=pts
 rows.append(dict(domain=t['domain'],input=t['kind'],dim=t['dim'],layer=t['layer'],iterations=r['accepted_updates'],TRAIN_BCE=pts[-1]['TRAIN_BCE'],TRAIN_AUROC=100*r['TRAIN_AUROC'],VAL_final=100*pts[-1]['VAL_AUROC'],VAL_best=100*r['best_VAL']['VAL_AUROC'],best_iteration=r['best_VAL']['iteration'],explained_variance=r['PCA']['variance_fraction'][[32,128,512].index(t['dim'])],stop_reason=r['stop_reason']))
rawrows=json.loads((raw/'CURVE_SUMMARY.json').read_text())['rows']
for r in rawrows:rows.append(dict(domain=r['domain'],input=r['input'],dim=5120,layer=r['layer'],iterations=r['accepted_updates'],TRAIN_BCE=r['TRAIN_BCE_final'],TRAIN_AUROC=None,VAL_final=r['VAL_final'],VAL_best=r['VAL_best'],best_iteration=r['best_iteration'],explained_variance=1.,stop_reason=r['stop_reason']))
for metric in ['VAL_AUROC','TRAIN_BCE']:
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
 fig,axs=plt.subplots(3,3,figsize=(15,10),layout='constrained')
 for i,d in enumerate(['Logic','Factuality','Science']):
  for j,k in enumerate(['last','e','c']):
   ax=axs[i,j];r=next(v for v in rawrows if v['domain']==d and v['input']==k);l=r['layer'];pts=json.loads((raw/d/f'layer_{l:02d}'/k/'CURVE.json').read_text())['points']
   for dim,color,ps in [(5120,'#555555',pts)]+[(n,c,lookup[d,k,n])for n,c in [(32,'#0072B2'),(128,'#D55E00'),(512,'#009E73')]]:
    scale=100 if metric=='VAL_AUROC' else 1
    ax.plot([x['iteration']for x in ps],[scale*x[metric]for x in ps],label='Raw5120'if dim==5120 else f'PCA{dim}',color=color,lw=1.3,ls='--'if dim==5120 else '-')
   ax.set_title(f"{d} | {dict(last='SAPLMA endpoint',e='Streaming e',c='Streaming c')[k]} | L{l}")
   ax.grid(alpha=.17)
   if metric=='VAL_AUROC':ax.set_ylim(40,80);ax.axhline(50,color='gray',ls=':',lw=.6)
   if i==2:ax.set_xlabel('Accepted LBFGS iteration')
   if j==0:ax.set_ylabel('VAL AUROC (%)'if metric=='VAL_AUROC'else 'TRAIN BCE')
 h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4)
 fig.suptitle('TRAIN-only PCA correction probes: '+('VAL AUROC'if metric=='VAL_AUROC'else 'TRAIN loss')+'; no TEST',fontsize=15)
 for suffix in ['png','pdf']:fig.savefig(F/(metric.lower()+'.'+suffix),dpi=230)
 if metric=='VAL_AUROC':
  for ax in axs.flat:ax.set_xlim(0,100)
  fig.suptitle('TRAIN-only PCA correction probes: first100 updates; VAL AUROC; no TEST',fontsize=15)
  for suffix in ['png','pdf']:fig.savefig(F/('val_auroc_first100.'+suffix),dpi=230)
 plt.close(fig)
(O/'SUMMARY.json').write_text(json.dumps(dict(rows=rows,TEST_evaluations=0),indent=2)+'\n')
with (O/'SUMMARY.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows))
