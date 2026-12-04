"""Render baseline-specific 3-model x 5-domain AUROC decomposition grids."""
import argparse,csv,json,re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODELS=[('qwen3_8_27b','Qwen3.8-27B'),('deepseek_r1_distill_llama_8b','DS-L8'),('gemma_4_31b_it','Gemma-4-31B-it')]
DOMAINS=['Math','Science','Logic','Multi-hop','Factuality']
METHODS={'step':['SAPLMA','HaMI','Global Mean','Streaming'],'prefix':['SAPLMA','HaMI','ICR Probe','LLM-Check','Global Mean','Streaming']}
PRE,POST='#0072B2','#D55E00'
def slug(s):return s.lower().replace(' ','_').replace('-','_')
def main(data_path,out):
 data=json.loads(data_path.read_text());rows=data['rows'];lookup={(r['level'],r['method'],r['model'],r['domain']):r for r in rows}
 assert len(lookup)==len(rows) and not data['unresolved']
 for r in rows:
  assert r['n']==r['n_pos']+r['n_neg_pre']+r['n_neg_post']
  assert abs(r['r']-r['n_neg_post']/(r['n_neg_pre']+r['n_neg_post']))<1e-15
  assert abs(r['AUROC']-((1-r['r'])*r['A_pre']+r['r']*r['A_post']))<1e-12
 out.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8b8b8','axes.labelcolor':'#252525','text.color':'#252525','svg.fonttype':'none','pdf.fonttype':42})
 manifest=[];cells=[]
 for level,methods in METHODS.items():
  for method in methods:
   fig,axes=plt.subplots(3,5,figsize=(16,8.6),sharey=True)
   count=0
   for i,(model,display) in enumerate(MODELS):
    for j,domain in enumerate(DOMAINS):
     ax=axes[i,j];row=lookup.get((level,method,model,domain));cell=dict(level=level,method=method,model=model,domain=domain,completed=row is not None)
     if row:cell.update({k:row[k] for k in ['A_pre','A_post','r','AUROC','n_pos','n_neg_pre','n_neg_post']})
     cells.append(cell)
     ax.set_ylim(0,113);ax.set_yticks([0,25,50,75,100]);ax.set_xlim(-.65,1.65);ax.set_xticks([0,1],['$A_{pre}$','$A_{post}$']);ax.tick_params(axis='x',length=0)
     ax.grid(axis='y',color='#e7e7e7',lw=.7);ax.set_axisbelow(True)
     if i==0:ax.set_title('Fact' if domain=='Factuality' else domain,pad=32,fontsize=13,fontweight='bold')
     if j==0:ax.set_ylabel(display+'\nAUROC (%)',fontsize=11,labelpad=11)
     if row:
      count+=1;values=[100*row['A_pre'],100*row['A_post']]
      ax.bar([0,1],values,width=.62,color=[PRE,POST],zorder=3)
      for x,y in enumerate(values):ax.text(x,y+1.6,f'{y:.2f}',ha='center',va='bottom',fontsize=11)
      ax.text(.5,1.015,f"r = {100*row['r']:.2f}%",ha='center',va='bottom',transform=ax.transAxes,fontsize=11)
      ax.axhline(50,color='#777777',ls=':',lw=.8,zorder=2)
     else:
      # No bars, zero values, or r are fabricated for unfinished cells.
      ax.set_facecolor('#fbfbfb')
   fig.suptitle(f'{level.title()} · {method}',x=.085,y=.995,ha='left',fontsize=18,fontweight='bold')
   fig.legend(handles=[Patch(color=PRE,label='$A_{pre}$'),Patch(color=POST,label='$A_{post}$')],loc='upper right',bbox_to_anchor=(.97,1.005),frameon=False,ncol=2,fontsize=13)
   fig.text(.085,.017,'Corrected seed43 TEST · fixed positive pool · r = post negatives / all negatives · blank = unfinished',fontsize=11,color='#555555')
   fig.subplots_adjust(left=.085,right=.985,bottom=.09,top=.895,wspace=.22,hspace=.52)
   stem=level+'_'+slug(method)
   fig.savefig(out/(stem+'.png'),dpi=180,facecolor='white');fig.savefig(out/(stem+'.pdf'),facecolor='white');plt.close(fig)
   manifest.append(dict(level=level,method=method,stem=stem,completed=count,total=15))
 data['figures']=manifest;data['cells']=cells;data['validation']={'max_reconstruction_error':max(r['reconstruction_error'] for r in rows),'previous_83_overlap_exact':True,'no_training_or_inference':True}
 (out/'decomposition.json').write_text(json.dumps(data,indent=2)+'\n')
 fields=['level','method','model','domain','completed','A_pre','A_post','r','AUROC','n_pos','n_neg_pre','n_neg_post']
 with (out/'decomposition.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(cells)
 parts=['\n<!-- baseline-decomposition-appendix:start -->','## Appendix: baseline decompositions','',f'Updated December 4, 2026: **{len(rows)} independently accepted Step/Prefix results**. Each grid has three model rows and five domain columns. Blue: $`A_{{\\mathrm{{pre}}}}`$; orange: $`A_{{\\mathrm{{post}}}}`$; both are TEST AUROC (%). The annotation is $`r`$, the percentage of negatives with some strictly earlier retained Prefix = 1, as defined in Section 2. All positives are held fixed. Unfinished cells are left blank, including configurations that are trained but not independently accepted.','', 'These numbers reuse the frozen selected models\' saved TEST predictions; no training or model inference is repeated. The weighted identity is checked separately in every filled cell before rounding.','', '[Full-precision numbers (CSV)](assets/2026-12-04-theory/decomposition.csv) · [Counts, validation and provenance (JSON)](assets/2026-12-04-theory/decomposition.json)','']
 for level in METHODS:
  parts.extend([f'### {level.title()}',''])
  for item in [x for x in manifest if x['level']==level]:
   stem=item['stem'];parts.extend(['<details class="appendix" markdown="1">',f'<summary>{item["method"]} — {item["completed"]}/15 completed</summary>','',f'![{level.title()} {item["method"]}: rows Qwen3.8-27B, DS-L8, Gemma-4-31B-it; columns Math, Science, Logic, Multi-hop, Fact. Each filled panel compares A_pre and A_post with r. Unfinished panels are blank.](assets/2026-12-04-theory/{stem}.png)','',f'[Full-size PNG](assets/2026-12-04-theory/{stem}.png) · [PDF](assets/2026-12-04-theory/{stem}.pdf)','','</details>',''])
 parts.extend(['<!-- baseline-decomposition-appendix:end -->',''])
 appendix=re.sub(r'(?<!!)\[([^\]]+)\]\(assets/([^)]+)\)',r'[\1](https://pillow-1.github.io/streaming_hd/weekly/assets/\2)','\n'.join(parts))
 (out/'appendix.md').write_text(appendix,encoding='utf-8')
 print(json.dumps({'figures':manifest,'filled_cells':len(rows),'blank_cells':len(cells)-len(rows),'max_reconstruction_error':data['validation']['max_reconstruction_error']}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.data,a.out)
