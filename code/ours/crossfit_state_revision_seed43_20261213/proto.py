import worker as w
from worker import ROOT,Inputs,write,snap,m,HERE,Path,np,torch,time,sys,os,fcntl
from revision import matrix,metrics,revise,logit
from sklearn.metrics import roc_auc_score
cfg=m.rd(HERE/'config.json')
d=['Science','Logic','Factuality'][int(sys.argv[1])]
home=ROOT/d;home.mkdir(exist_ok=True,parents=True)
owner=(home/'owner').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
pin=cfg['pins'][d];layer=pin['layer']
def meta(t):
 L=[len(r['retained_original_step_ids']) for r in t.records]
 return L,np.split(np.arange(len(t.y)),np.cumsum(L)[:-1])
def fit():
 m.setup()
 data=Inputs(d,layer,['train'])
 t=data.data['train'];x=torch.cat(data.rows['train']).cuda()
 L,idx=meta(t)
 y=torch.tensor(t.y,device='cuda',dtype=torch.float32);c=torch.tensor(t.c,device='cuda',dtype=torch.float32)
 fam={r['sample_id']:r['question_family_id'] for r in m.rd(HERE/'SPLIT.json')['domains'][d]['records'] if r['split']=='train'}
 g=np.array([fam[r['sample_id']] for r in t.records])
 assert len(set(g))==len(g)
 oof=np.full((len(y),3),np.nan)
 for k,fold in enumerate(np.array_split(np.random.default_rng(43).permutation(len(g)),5)):
  fitids=np.setdiff1d(np.arange(len(g)),fold)
  assert not set(g[fold])&set(g[fitids])
  path=home/f'fold{k}.npz'
  if path.exists():
   with np.load(path) as z:
    assert np.array_equal(z['idx'],np.concatenate([idx[i] for i in fold]))
    oof[z['idx']]=z['pred']
   continue
  torch.manual_seed(42);rng=np.random.default_rng(42)
  net=w.StateModel(5120).cuda()
  opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01)
  state=home/f'fold{k}.pt';start=0
  if state.exists():
   sv=torch.load(state,map_location='cpu',weights_only=False)
   net.load_state_dict(sv['net']);opt.load_state_dict(sv['opt']);start=sv['epoch'];rng.bit_generator.state=sv['rng']
  for epoch in range(start,pin['epoch']):
   net.train()
   for group,_ in w.batches(t.records,rng.permutation(fitids).tolist()):
    j=torch.tensor(np.concatenate([idx[i] for i in group]),device='cuda')
    opt.zero_grad(set_to_none=True)
    out=net.forward_batch(x[j],[L[i] for i in group])
    loss=w.marginal_bce(out,y[j],c[j]);loss.backward();opt.step()
   assert torch.isfinite(loss)
   m.atomic_torch(state,dict(epoch=epoch+1,net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state))
  net.eval()
  with torch.no_grad():
   for group,_ in w.batches(t.records,fold.tolist()):
    j=np.concatenate([idx[i] for i in group])
    oof[j]=net.forward_batch_events(x[torch.tensor(j,device='cuda')],[L[i] for i in group])[:,:3].cpu().numpy()
  j=np.concatenate([idx[i] for i in fold]);snap(path,idx=j,pred=oof[j])
  print('OOF',d,k,len(j),flush=True)
 assert np.isfinite(oof).all()
 snap(home/'TRAIN_OOF.npz',position_id=t.keys,pred=oof)
 return t,oof.T
def features(q,p,rho):
 A=matrix(q,p)[:,:-6]
 elapsed=np.arange(len(q))
 f=[rho,logit(rho),np.cumsum(q),np.cumsum(p),np.maximum.accumulate(q),np.log1p(elapsed)]
 resolved=np.zeros(len(q));carry=np.zeros(len(q));shock=np.zeros(len(q))
 for j in range(1,len(q)):
  resolved[j]=p[j-1]*rho[j]*(1-q[j])
  carry[j]=p[j-1]*(1-rho[j])*(1-q[j])
  shock[j]=p[j]-q[j]-carry[j]
 f.extend([resolved,carry,shock,np.cumsum(resolved),np.cumsum(shock)])
 for x in [q,rho,p,resolved,shock]:
  for rate in [.1,.5]:
   hist=np.zeros(len(x))
   for j in range(1,len(x)):hist[j]=rate*x[j-1]+(1-rate)*hist[j-1]
   f.extend([hist,x-hist])
 return np.column_stack([A,*f])
def run():
 t,(q,p,rho)=fit();v=m.Dataset(d,'val')
 assert not set(v.group)&set(t.group)
 f=ROOT.parent/cfg['base']/d/w.ARM/f'layer_{layer:02d}'/'val.npz'
 assert m.sha(f)==pin['val_prediction_sha256']
 with np.load(f) as z:
  assert all(np.array_equal(z[n],a) for n,a in [('position_id',v.keys),('y',v.y),('c',v.c)])
  u=z['probability'][:,0];b=z['probability'][:,:2].sum(1);vr=z['rho'].reshape(-1)
 with np.load(ROOT.parent/cfg['prior_ridge']/d/'val.npz') as k:
  assert np.array_equal(k['position_id'],v.keys)
  ridge=k['q']
 L,I=meta(t);M,J=meta(v)
 def feats(q,p,rho,I):
  return np.concatenate([features(q[i],p[i],rho[i]) for i in I])
 X=np.concatenate([feats(q,p,rho,I),feats(u,b,vr,J)])
 assert np.isfinite(X).all()
 np.testing.assert_allclose(X[:4 if L[0]>=4 else 1],features(q[I[0][:4]],p[I[0][:4]],rho[I[0][:4]])[:4 if L[0]>=4 else 1])
 yy,cc=v.y.astype(bool),v.c.astype(bool)
 out=dict(domain=d,source=m.sha(HERE/'proto.py'),test='NOT_RUN',base=metrics(u,b,yy,cc,J),val={},n=len(q))
 Q=np.r_[q,u];P=np.r_[p,b]
 K=np.divide(P-Q,1-Q,out=np.zeros_like(Q),where=Q<1).clip(0,1)
 i=np.where(t.y==0)[0];j=len(q)+np.arange(len(u));targets=np.r_[t.c,np.zeros(len(u))]
 for a in [1,2,3]:
  weight=np.ones(len(X))
  if a==3:
   weight[:len(q)]=np.repeat(1/np.sqrt(L),L);weight/=weight[i].mean()
  pred=revise(X[:,:34] if a==1 else X,targets,K,i,j,weight)
  snap(home/f'CF{a}.npz',position_id=v.keys,k=pred)
  for name,step in [('Step',u),('ridge',ridge)]:
   pv=step+(1-step)*pred
   val=metrics(step,pv,yy,cc,J)
   assert abs(100*roc_auc_score(cc,pv)-val[3])<1e-6
   out['val'][f'CF{a}_{name}']=val
  print('CF',a,np.round(np.array(val)-out['base'],3),flush=True)
 write(home/'SCREEN.json',out)
run()

