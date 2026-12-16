"""Cetus side. Emit only deidentified match offsets, lengths, coverage and alignment digests."""
import re, json, hashlib, zlib, base64, sys
from pathlib import Path
import pyarrow.parquet as pq
root=Path('assets/labels_seed43/qwen3_8_27b/data')
num=r'(?<![\w.])\d+(?:\.\d+)?(?!\w|\.\d)'
name=r"\b[A-Z][a-z]{2,}(?:[ -][A-Z][a-z]{2,}){0,3}\b|\b[A-Z]{2,8}\b"
stop=set("thus hence so therefore let suppose consider first next then wait now but well this that the from for since if using given when however alternatively step finally also note because there what which maybe checking check need yes not true false and sum simplify solution answer okay here each another similarly problem example according has can both after".split())
tok=re.compile(num+'|'+name)
reject=re.compile(r'\b(?:not|wrong|incorrect|mistake|erroneous|instead of|rather than|discard|reject|false|misread|miscalculated)\b',re.I)
cue=re.compile(r'(?:=|→|⇒|\b(?:is|are|was|equals|gives|yields|becomes|obtain|get|answer is|result is|conclude|therefore|thus|hence)\b)[\s,:$\\{}]*(?:the\s+)?$',re.I)
def parse(text,question):
    outs=set();uses=set();denied=set()
    text=re.sub(r'(?<=\d),(?=\d{3}\b)','',text)
    for m in tok.finditer(text):
        k=m.group().lower()
        if k in stop or k in question or (k[0].isdigit() and float(k)<=2):continue
        left=text[:m.start()];right=text[m.end():]
        if reject.search(left[-32:]) or reject.match(right.lstrip(' ,.:$')[:22]) or re.match(r'\s+(?:is|was)\s+(?:wrong|incorrect|false)',right,re.I):
            denied.add(k);continue
        if cue.search(left[-50:]) and not re.match(r'\s*(?:[+\-*/×÷]|\\(?:times|cdot|div))',right):
            outs.add(k)
        elif (re.match(r'\s*(?:[+\-*/×÷]|\\(?:times|cdot|div))',right) or
              re.search(r'(?:[+\-*/×÷]|\\(?:times|cdot|div))\s*$',left) or
              re.search(r'\b(?:using|from|with|given|substitute|plug in|apply|by|because|since|as|for|if|assume|based on)\s+(?:the\s+)?$',left[-35:],re.I) or
              (not k[0].isdigit() and re.match(r'\s+(?:is|was|has|had|did|does|in|can|must|will|and|or|of)\b',right,re.I))):
            uses.add(k)
    return outs-denied,uses-denied,denied
for d in ['Science','Math','Factuality','Logic','Multi-hop']:
    cols='sample_id original_steps retained_original_step_ids step_hallucination prefix_hallucination question'.split()
    data=pq.read_table(root/d/'val.parquet',columns=cols,use_threads=False).to_pylist()
    dig=hashlib.sha256();rows=[]
    for x in sorted(data,key=lambda x:x['sample_id']):
        ids=x[cols[2]];assert ids==sorted(set(ids)) and len(ids)==len(x[cols[3]])==len(x[cols[4]])
        q={m.group().lower() for m in tok.finditer(x['question'])}
        src={};traj=[];history={}
        for t,(i,y,c) in enumerate(zip(ids,x[cols[3]],x[cols[4]])):
            dig.update(f"{x['sample_id']}:{i},{y},{c}\n".encode())
            text=x['original_steps'][i];out,use,neg=parse(text,q)
            traj.append([len(text.split()),len(out),len(use),sorted(set(src[k] for k in use if k in src)),sorted(set(src[k] for k in neg if k in src))])
            # Sensitivity check: any earlier mention of a quantity, proper name or content bigram.
            words=re.findall(r"[a-zA-Z]{4,}",text.lower())
            terms={m.group().lower() for m in tok.finditer(text) if m.group().lower() not in stop and not (m.group()[0].isdigit() and float(m.group())<=2)}
            terms.update(a+' '+b for a,b in zip(words,words[1:]) if a not in stop and b not in stop)
            terms={v for v in terms if v not in q and v not in x['question'].lower()}
            traj[-1].append(sorted({history[v] for v in terms if v in history}))
            for k in terms:history[k]=t
            for k in out:src[k]=t
        rows.append(traj)
    print(d,dig.hexdigest(),base64.b64encode(zlib.compress(json.dumps(rows,separators=(',',':')).encode())).decode(),flush=True)
