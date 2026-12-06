"""Maintain only independently accepted diagnostic numerical records."""
import json,hashlib
from pathlib import Path
SOURCE=Path(__file__).resolve().parent;WS=next(p for p in SOURCE.parents if (p/'MEMORY.md').exists());EXP=WS/'experiments/simple_streaming_framework_exploration/readout'/SOURCE.name
domains=['Science','Logic','Factuality'];results={d:json.loads((EXP/'result'/(d+'.json')).read_text())for d in domains if (EXP/'result'/(d+'.json')).exists()}
assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' for v in results.values())
status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(results)==3 else 'PARTIAL_INDEPENDENTLY_ACCEPTED'
text='# Raw correction versus continuation probes\n\n'+status+'. No centering, standardization, L2 feature normalization or new backbone inference. Same raw-feature logistic objective for all three representations.\n\n'
text+='| Configuration | Raw input |\n|---|---|\n| SAPLMA endpoint | Current original Step final token |\n| Streaming Step | Fixed step exponential pool |\n| Streaming Prefix | Fixed full visible Prefix exponential pool |\n\n'
for part in ['train','val','test']:
 text+='## '+part.upper()+' AUROC (%)\n\n| Configuration | Math | Science | Logic | Multi-hop | Fact |\n|---|---:|---:|---:|---:|---:|\n'
 for kind,label in [('last','SAPLMA endpoint'),('e','Streaming Step'),('c','Streaming Prefix')]:
  row=['' if d not in results else format(results[d]['summary'][kind][part]['AUROC']*100,'.2f') for d in ['Math','Science','Logic','Multi-hop','Factuality']]
  text+='| '+label+' | '+' | '.join(row)+' |\n'
 text+='\n'
text+='## Selected layers and counts\n\n| Domain | Input | Layer | TRAIN positions | VAL positions | TEST positions | TEST corrections | TEST continuations | Iterations | Max abs gradient |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for d,v in results.items():
 for kind,a in v['summary'].items():text+='| '+d+' | '+kind+' | '+str(a['layer'])+' | '+' | '.join(str(a['positions'][p])for p in ['train','val','test'])+' | '+str(a['correction'])+' | '+str(a['continuation'])+' | '+str(a['iterations'])+' | '+format(a['gradient_max_abs'],'.4g')+' |\n'
text+='\nEligibility: valid retained label at the immediately previous original Step with Prefix=1, current Step=0. Correction (current Prefix=0) is positive. Labels define eligibility/targets only, not input features. TRAIN-only fitting; VAL AUROC, then AP, then lower layer selects a head independently for each input/domain. Same frozen selected head is reported on all three splits; TEST once.\n\n'
text+='Objective: mean unweighted BCE + ||w||虏/(2N), unpenalized intercept; weights/bias zero initialized; FP32 LBFGS strong_wolfe, lr1, max100 iterations. Raw5120-dimensional inputs. CPU-completed candidates retained; GPU continuation synthetic logits/objective/gradient checked. Each layer reads causal frozen features once for all three input types; original feature trees retained.\n\n'
text+='Limits: adjacent correction event diagnosis, not all recovered-state positions; no matching for length, position or error history; fixed solver budget, not proof of convergence or absence of hidden-state information. Previously standardized probes are unmatched references, not this control.\n'
(EXP/'result/RESULTS.md').write_text(text,encoding='utf-8')
cfg=json.loads((SOURCE/'config.json').read_text());cfg['status']=status
for p in [SOURCE/'config.json',EXP/'config.json']:p.write_text(json.dumps(cfg,indent=2)+'\n')
readme=(EXP/'README.md').read_text(encoding='utf-8');marker='\n## Accepted numerical results\n';readme=readme.split(marker)[0];readme=readme.replace('| Running; final metrics pending |','| Independently accepted |') if len(results)==3 else readme;(EXP/'README.md').write_text(readme+marker+'\n'+text,encoding='utf-8')
files=[p for p in (EXP/'result').iterdir() if p.suffix in ['.json','.md'] and p.name!='index.json']
(EXP/'result/index.json').write_text(json.dumps(dict(status=status,kind='diagnostic_not_baseline_detection',hash_format='UTF8_LF_public_files',accepted_domains=list(results),pending_domains=[d for d in domains if d not in results],candidate_fits_per_domain=192,TEST_calls_per_domain=3,normalization='NONE',entries=[dict(file=p.name,SHA256=hashlib.sha256(p.read_text(encoding='utf-8').encode('utf-8')).hexdigest())for p in sorted(files)]),indent=2)+'\n')
print(json.dumps(dict(status=status,accepted=list(results))))
