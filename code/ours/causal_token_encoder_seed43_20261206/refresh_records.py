from pathlib import Path
import json,re
workspace=next(p for p in Path(__file__).resolve().parents if (p/'MEMORY.md').exists())
exp=workspace/'experiments/simple_streaming_framework_exploration/readout/causal_token_encoder_seed43_20261206'
results={d:json.loads((exp/'result'/(d+'.json')).read_text()) for d in ['Logic','Factuality','Science'] if (exp/'result'/(d+'.json')).exists()}
assert all(v['status']=='INDEPENDENT_SAVED_PREDICTIONS_ACCEPTED' for v in results.values())
status='COMPLETE_INDEPENDENTLY_ACCEPTED' if len(results)==3 else 'PARTIAL_INDEPENDENTLY_ACCEPTED'
previous=json.loads((exp/'result/index.json').read_text(encoding='utf-8')) if (exp/'result/index.json').exists() else {}
index=dict(previous,status=status,configuration='CausalTokenEncoder64L1',completed_domains=sorted(results),pending_domains=[d for d in ['Logic','Factuality','Science'] if d not in results],results=[dict(domain=d,path=d+'.json',status=v['status']) for d,v in results.items()])
if len(results)==3:
    index.update(run_state='COMPLETE_INDEPENDENTLY_ACCEPTED',pending_details={})
(exp/'result/index.json').write_text(json.dumps(index,indent=2))
text=(exp/'README.md').read_text(encoding='utf-8');text=text.replace('PARTIAL_INDEPENDENTLY_ACCEPTED',status).replace('Two-domain/single-seed','Single-seed')
domains=['Math','Science','Logic','Multi-hop','Factuality']
for level,title in [('step','Step'),('prefix','Prefix')]:
 start=text.index('## '+title+' TEST AUROC');end=text.find('\n## ',start+5);end=len(text) if end<0 else end
 part=text[start:end];values=['' if d not in results else format(results[d]['metrics'][level]['AUROC']*100,'.2f') for d in domains]
 row='|Simple Streaming (causal token encoder64L1)|'+'|'.join(values)+'|'
 part=re.sub(r'^\|Simple Streaming \(causal token encoder64L1\)\|.*$',lambda _:row,part,flags=re.M)
 text=text[:start]+part+text[end:]
for domain,record in results.items():
 vals=[record['decomposition'][level][key]*100 for level,key in [('step','A_pre'),('step','A_post'),('prefix','A_pre'),('prefix','A_post')]]
 row='|'+domain+'|'+str(record['selection']['layer'])+'|'+'|'.join(format(x,'.2f') for x in vals)+'|'
 text=re.sub(r'^\|'+re.escape(domain)+r'\|.*$',lambda _:row,text,flags=re.M)
(exp/'README.md').write_text(text,encoding='utf-8');(exp/'result/RESULTS.md').write_text(text,encoding='utf-8')
print(json.dumps(dict(status=status,completed=list(results),pending=index['pending_domains'])))
