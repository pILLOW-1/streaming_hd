"""Plot accepted Simple-style fixed/learnable correction-probe training."""
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent;W=next(p for p in S.parents if(p/'MEMORY.md').exists());E=W/'experiments/simple_streaming_framework_exploration/readout'/S.name;R=E/'result';F=R/'figures';F.mkdir(exist_ok=True)
a=json.loads((R/'reports/INDEPENDENT_ACCEPTANCE.json').read_text());assert a['task_count']==6 and a['TEST_evaluations']==0;lookup={};summary=[]
for row in a['tasks']:
 t=row['task'];points=json.loads((R/row['curve_path']).read_text())['points'];lookup[t['domain'],t['arm']]=points;b=row['best_VAL'];z=row['last'];summary.append(dict(domain=t['domain'],arm=t['arm'],layer=t['layer'],best_epoch=b['epoch'],trained_epochs=row['epochs'],optimizer_updates=row['optimizer_updates'],selected_TRAIN_AUROC=100*b['TRAIN_AUROC'],selected_VAL_AUROC=100*b['VAL_AUROC'],selected_TRAIN_BCE=b['TRAIN_BCE'],final_TRAIN_AUROC=100*z['TRAIN_AUROC'],final_VAL_AUROC=100*z['VAL_AUROC'],stop_reason=row['stop_reason']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
fig,axs=plt.subplots(3,2,figsize=(13,11),layout='constrained')
for i,d in enumerate(['Logic','Factuality','Science']):
 for j,arm in enumerate(['FixedExpAdam','LearnableExpAdam']):
  pts=lookup[d,arm];ax=axs[i,j];x=[p['epoch']for p in pts]
  for key,color,label in [('TRAIN_AUROC','#0072B2','TRAIN'),('VAL_AUROC','#D55E00','VAL')]:ax.plot(x,[100*p[key]for p in pts],color=color,label=label)
  r=next(r for r in summary if r['domain']==d and r['arm']==arm);ax.axvline(r['best_epoch'],color='gray',ls=':',lw=1);ax.set_title(d+' | '+arm);ax.set_ylim(35,100);ax.grid(alpha=.15)
  if i==2:ax.set_xlabel('Epoch')
  if j==0:ax.set_ylabel('AUROC (%)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2);fig.suptitle('Correction probes: Simple training, fixed vs learnable Step pooling; no TEST')
for suffix in ['png','pdf']:fig.savefig(F/('train_val_auroc.'+suffix),dpi=240)
plt.close(fig)
for metric in ['VAL_AUROC','TRAIN_BCE']:
 fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
 for ax,d in zip(axs,['Logic','Factuality','Science']):
  for arm,color in [('FixedExpAdam','#555555'),('LearnableExpAdam','#009E73')]:
   pts=lookup[d,arm];ax.plot([p['epoch']for p in pts],[(100 if metric=='VAL_AUROC'else 1)*p[metric]for p in pts],label=arm,color=color)
  ax.set_title(d);ax.set_xlabel('Epoch');ax.grid(alpha=.15)
  if metric=='VAL_AUROC':ax.set_ylim(35,85)
 axs[0].set_ylabel('VAL AUROC (%)'if metric=='VAL_AUROC'else 'TRAIN BCE');fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
 for suffix in ['png','pdf']:fig.savefig(F/(metric.lower()+'.'+suffix),dpi=240)
 plt.close(fig)
(R/'SUMMARY.json').write_text(json.dumps(dict(rows=summary,TEST_evaluations=0),indent=2)+'\n')
with(R/'SUMMARY.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print(json.dumps(summary))
