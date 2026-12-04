"""Token geometry only. No model inference or hidden-state pooling."""
import argparse,json,time,os
from pathlib import Path
import numpy as np

TASK_LAYERS={'Logic':{'step':51,'prefix':37},'Factuality':{'step':51,'prefix':51},'Science':{'step':51,'prefix':50},'Math':{'step':51,'prefix':1},'Multi-hop':{'step':51,'prefix':64}}

def decode(x):
    return (x.astype(np.uint32)<<16).view(np.float32) if x.dtype==np.uint16 else x.astype(np.float32)

def distances(x):
    x=x.astype(np.float64);a,b=x[1:],x[:-1];d=a-b
    na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    den=na*nb
    cos=1-np.divide(np.sum(a*b,axis=1),den,out=np.full(len(a),np.nan),where=den>0)
    rel=np.divide(np.linalg.norm(d,axis=1),nb,out=np.full(len(a),np.nan),where=nb>0)
    return np.stack([cos,rel,np.log(np.maximum(na,1e-300)/np.maximum(nb,1e-300))],axis=1)

def selftest():
    x=np.array([[1.,0.],[0.,1.],[0.,2.]])
    np.testing.assert_allclose(distances(x)[:,0],[1,0]);np.testing.assert_allclose(distances(x)[:,1],[2**.5,1])
    bits=(x.astype(np.float32).view(np.uint32)>>16).astype(np.uint16);np.testing.assert_array_equal(decode(bits),x)
    print('NUMERIC_GATE_PASS',flush=True)

def run(mapping,output):
    v=json.loads(Path(mapping).read_text());domain=v['domain'];layers=v['layers'];out=Path(output);out.mkdir(parents=True,exist_ok=True)
    counts={};sums={};trajectory=[];start=time.time();skipped=0
    for nr,row in enumerate(v['rows']):
        ids=row['retained_original_step_ids'];ys={'step':row['step_hallucination'],'prefix':row['prefix_hallucination']};spans=row['all_spans'];origin=row['origin']
        pending={}
        for task,layer in TASK_LAYERS[domain].items():
            if layer not in layers:continue
            for i in range(1,len(ids)):
                if ids[i]!=ids[i-1]+1:continue
                a,b=ys[task][i-1:i+1]
                if a not in [0,1] or b not in [0,1]:continue
                # Keep 00/11 controls, without pretending unmatched boundaries are matched.
                s,e=spans[ids[i]];pending.setdefault(layer,[]).append((task,str(a)+str(b),s-origin,e-origin))
        if not pending:continue
        raw=np.load(row['file']['path'],mmap_mode='r',allow_pickle=False)
        assert raw.dtype==np.uint16 and raw.shape[-1]==5120
        if row.get('verified_signatures'):
            st=os.stat(row['file']['path']);sig=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
            assert sig==row['verified_signatures']['native'],'Indexed immutable source signature changed'
        local={}
        for layer,events in pending.items():
            bank=raw[row['layers'].index(layer)] if raw.ndim==3 else raw
            offset=row.get('token_offset',0);length=row['end']-origin
            # Scan each trajectory once in bounded chunks, irrespective of event overlap.
            metrics=np.full((length,3),np.nan)
            for j in range(1,length,256):
                end=min(length,j+256);x=decode(bank[offset+j-1:offset+end]);assert np.isfinite(x).all();metrics[j:end]=distances(x)
            for task,state,s,e in events:
                if not 0<=s<e<=length:raise ValueError('Illegal token interval')
                for align,anchor in [('start',s),('end',e-1)]:
                    idx=anchor+np.arange(-64,65);valid=(idx>=1)&(idx<length);curve=np.full((129,3),np.nan);curve[valid]=metrics[idx[valid]]
                    key='|'.join([row['split'],task,state,align]);local.setdefault(key,[]).append(curve)
        for key,curves in local.items():
            arr=np.stack(curves);valid=np.isfinite(arr);n=valid.sum(axis=0);sm=np.nansum(arr,axis=0);mean=np.divide(sm,n,out=np.full_like(sm,np.nan),where=n>0)
            ok=np.isfinite(mean);sums.setdefault(key,np.zeros((129,3)));counts.setdefault(key,np.zeros((129,3),int));sums[key]+=np.nan_to_num(mean);counts[key]+=ok
            trajectory.append({'family':row['question_family_id'],'sample':row['sample_id'],'key':key,'event_count':len(curves),'mean':mean.tolist()})
        if nr%20==0:
            tmp=out/'PROGRESS.pending';tmp.write_text(json.dumps({'rows':nr+1,'total':len(v['rows']),'elapsed':time.time()-start}));tmp.replace(out/'PROGRESS.json')
    result={'domain':domain,'layers':TASK_LAYERS[domain],'metrics':['adjacent_cosine_distance','relative_L2','log_norm_ratio'],'token_offsets':list(range(-64,65)),'aggregation':'equal trajectory means; unmatched 00/11 descriptive controls, not matched causal contrasts','curves':{k:{'mean':np.divide(sums[k],counts[k],out=np.full((129,3),np.nan),where=counts[k]>0).tolist(),'trajectory_count':counts[k].tolist()} for k in sums},'rows':len(v['rows']),'elapsed':time.time()-start}
    (out/'TRAJECTORY.private.json').write_text(json.dumps(trajectory));(out/'AGGREGATES.json').write_text(json.dumps(result));(out/'COMPLETE.json').write_text(json.dumps({'status':'TOKEN_GEOMETRY_COMPUTED','rows':len(v['rows']),'seconds':time.time()-start}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mapping');p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    else:run(a.mapping,a.output)
