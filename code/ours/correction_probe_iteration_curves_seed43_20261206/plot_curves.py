"""Publication-quality TRAIN/VAL-only curves from accepted numeric traces."""
from pathlib import Path
import json,csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SOURCE=Path(__file__).resolve().parent;WS=next(p for p in SOURCE.parents if(p/'MEMORY.md').exists());EXP=WS/'experiments/simple_streaming_framework_exploration/readout'/SOURCE.name;OUT=EXP/'result';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
report=json.loads((OUT/'reports/INDEPENDENT_ACCEPTANCE.json').read_text());assert report['TEST_evaluations']==0
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'lines.linewidth':1.6,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
domains=['Logic','Factuality','Science'];kinds=['last','e','c'];names={'last':'SAPLMA endpoint','e':'Streaming step pool','c':'Streaming prefix pool'};traces={};table=[]
for r in report['tasks']:
 t=r['task'];p=json.loads((OUT/r['curve_path']).read_text());points=p['points'];traces[t['domain'],t['kind']]=(t,points,r)
 lookup={v['iteration']:v for v in points};a=lookup.get(100);b=lookup.get(80);last=points[-1]
 table.append(dict(domain=t['domain'],input=t['kind'],layer=t['layer'],accepted_updates=r['accepted_updates'],optimizer_iterations=r['optimizer_iterations'],stop_reason=r['stop_reason'],VAL_80=None if b is None else b['VAL_AUROC']*100,VAL_100=None if a is None else a['VAL_AUROC']*100,VAL_final=last['VAL_AUROC']*100,VAL_best=r['best_VAL']['VAL_AUROC']*100,best_iteration=r['best_VAL']['iteration'],delta_80_100_pp=None if a is None or b is None else 100*(a['VAL_AUROC']-b['VAL_AUROC']),delta_100_final_pp=None if a is None else 100*(last['VAL_AUROC']-a['VAL_AUROC']),tail20_delta_pp=r['VAL_tail20_change_pp'],TRAIN_BCE_100=None if a is None else a['TRAIN_BCE'],TRAIN_BCE_final=last['TRAIN_BCE'],final_gradient=last['gradient_max_abs']))
allvals=[v['VAL_AUROC']*100 for t,p,r in traces.values()for v in p];lo=max(0,np.floor(min(allvals)/5)*5);hi=min(100,np.ceil(max(allvals)/5)*5)
for metric in ['train_loss','val_auroc']:
 fig,axs=plt.subplots(3,3,figsize=(12,8.8),layout='constrained')
 for row,d in enumerate(domains):
  for col,k in enumerate(kinds):
   ax=axs[row,col];t,pts,r=traces[d,k];x=[p['iteration']for p in pts]
   if metric=='train_loss':
    ax.plot(x,[p['TRAIN_BCE']for p in pts],color='#264653',label='TRAIN BCE');ax.plot(x,[p['TRAIN_objective']for p in pts],color='#E76F51',ls='--',lw=1.2,label='TRAIN objective (+L2)');ax.set_ylim(bottom=0)
   else:
    ax.plot(x,[100*p['VAL_AUROC']for p in pts],color='#2A9D8F',label='VAL AUROC');ax.axhline(50,color='#B0BEC5',ls=':',lw=.8);ax.set_ylim(lo,hi);ax.scatter([x[-1]],[100*pts[-1]['VAL_AUROC']],color='#264653',s=16,zorder=3)
   ax.axvline(100,color='#D4A252',ls='--',lw=1,label='Former 100-iteration cap');ax.set_xlim(0,max(105,x[-1]*1.03));domain='Fact'if d=='Factuality'else d
   ax.set_title(f'{domain} | {names[k]} | L{t["layer"]}');ax.text(.98,.97,f'N={x[-1]}\n{r["stop_reason"].replace("_"," ")}',transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#555555',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=2))
   if row==2:ax.set_xlabel('Accepted LBFGS iteration')
   if col==0:ax.set_ylabel('TRAIN loss'if metric=='train_loss'else 'VAL AUROC (%)')
 handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=len(labels));fig.suptitle(('TRAIN loss'if metric=='train_loss'else 'Validation AUROC')+' across accepted optimizer updates\nNine fixed probes; raw features; TRAIN/VAL only',fontsize=14)
 for suffix in ['png','pdf']:fig.savefig(FIG/(metric+'.'+suffix),dpi=300)
 plt.close(fig)
(OUT/'CURVE_SUMMARY.json').write_text(json.dumps(dict(TEST_evaluations=0,rows=table,plot_versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__)),indent=2)+'\n',encoding='utf-8')
with (OUT/'CURVE_SUMMARY.csv').open('w',encoding='utf-8',newline='')as f:
 writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
print(json.dumps(table))
