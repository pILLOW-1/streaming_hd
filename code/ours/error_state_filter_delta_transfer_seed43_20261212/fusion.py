import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='4'
from cross import *
def load_view(d,k,j):
    f=L/f'views_{d}_47_{k}.npy'
    if j==0:assert m.sha(f)==m.rd(R/'reports'/f'{f.stem}.json')['sha']
    return torch.from_numpy(np.array(np.load(f,mmap_mode='r')[:,j],dtype=np.float32)).cuda()
def multiview(d):
    for j in range(5):
        f=L/f'{d}_oof_{j}.npz'
        if f.exists():continue
        parts={}
        for k in ('train','val'):
            z=m.Dataset(d,k)
            parts[k,d]=load_view(d,k,j),[len(r['retained_original_step_ids']) for r in z.records],torch.tensor(np.stack([z.y,z.c],1),dtype=torch.float32,device='cuda')
        representation(d,parts,j)
        del parts
def read(d):
    vals=[]
    for j in (47,0,1,2,3,4):
        a=np.load(L/f'{d}_oof_{j}.npz')
        vals.append([a[k].reshape(-1,4,2).mean(1) for k in ['oof','val']])
    def build(i):
        v=np.stack([x[i] for x in vals],1)
        lens=a['vlens' if i else 'lens']
        lengths=a['val_lengths' if i else 'train_lengths']
        avg=v[:,[0,2,3,4,5]].mean(1)
        return np.column_stack([temporal(avg,lens,lengths),v.reshape(len(v),-1),v.std(1)]),v
    z=m.Dataset(d,'val')
    labels[d]=(z.y.astype(bool),z.c.astype(bool),z.prior.astype(bool))
    return build(0)[0],build(1),a['y']
def fit(domain,res):
    ds=[domain]
    data={d:read(d) for d in ds}
    x=np.concatenate([data[d][0] for d in ds])
    y=np.concatenate([data[d][2] for d in ds])
    preds={d:[] for d in ds}
    for t in (0,1):
        clf=HistGradientBoostingClassifier(learning_rate=.08,max_iter=90,min_samples_leaf=50,max_leaf_nodes=11,l2_regularization=4,early_stopping=False,random_state=42)
        clf.fit(x,y[:,t])
        for d in ds:preds[d].append(clf.decision_function(data[d][1][0]))
    for d in ds:
        v,raw=data[d][1]
        z=np.column_stack(preds[d])
        for i,name in enumerate(['pool','first','last','mean','std','max']):
            res.setdefault(name,{})[d]=metrics(raw[:,i],d)
        res.setdefault('average',{})[d]=metrics(v[:,:2],d)
        for a in (.5,1):
            res.setdefault('local'+str(a),{})[d]=metrics(a*z+(1-a)*v[:,:2],d)
        (R/'fusion.json').write_text(json.dumps(res))
        print(d,len(ds),'done',flush=True)
if __name__=='__main__':
    init()
    results={}
    for d in D:
        multiview(d)
        fit(d,results)
