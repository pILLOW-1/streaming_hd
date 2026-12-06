"""TRAIN-only centered randomized PCA. No scaling, whitening or label input."""
import torch,hashlib,time

def fit_project(train,val,q=544,niter=4,keep=512,path=None):
 assert train.ndim==val.ndim==2 and train.shape[1]==val.shape[1]
 assert q<=min(train.shape) and keep<=q
 begin=time.time();torch.manual_seed(42)
 with torch.no_grad():
  mean=train.mean(dim=0,keepdim=True);a=train-mean;b=val-mean
  u,s,v=torch.pca_lowrank(a,q=q,center=False,niter=niter)
  basis=v[:,:keep].contiguous();raw_ortho=float((basis.T@basis-torch.eye(keep,device=basis.device)).abs().max());assert torch.isfinite(basis).all()
  repair=raw_ortho>=2e-4
  if repair:
   assert raw_ortho<.01,('Unexpectedly large PCA orthogonality error',raw_ortho)
   basis=torch.linalg.qr(basis.double(),mode='reduced').Q.float().contiguous()
  ortho=float((basis.T@basis-torch.eye(keep,device=basis.device)).abs().max());assert ortho<2e-4,('PCA reorthogonalization failed',raw_ortho,ortho)
  x=a@basis;xv=b@basis
  total=float(a.square().sum());fractions=[float(x[:,:d].square().sum())/total for d in [32,128,512]if d<=keep]
  assert torch.isfinite(x).all() and torch.isfinite(xv).all() and torch.all(s[:-1]>=s[1:])
  basis_sha=hashlib.sha256(basis.cpu().numpy().tobytes()).hexdigest();mean_sha=hashlib.sha256(mean.cpu().numpy().tobytes()).hexdigest()
  if path is not None:torch.save(dict(mean=mean.cpu(),basis=basis.cpu(),singular_values=s[:keep].cpu(),fit_split='train',seed=42),path)
 pin=dict(method='torch.pca_lowrank',fit_split='train',mean_subtraction='TRAIN mean only',whitening=False,scaling=False,q=q,niter=niter,keep=keep,seed=42,orthogonality_max_abs=ortho,raw_orthogonality_max_abs=raw_ortho,FP64_QR_reorthogonalization=repair,variance_fraction=fractions,variance_fraction_dimensions=[d for d in [32,128,512]if d<=keep],basis_SHA256=basis_sha,mean_SHA256=mean_sha,seconds=time.time()-begin)
 return x,xv,pin

def gate():
 torch.manual_seed(7);a=torch.randn(64,20,device='cuda');b=torch.randn(11,20,device='cuda')
 x,v,pin=fit_project(a,b,16,2,12)
 x2,v2,pin2=fit_project(a,b+1000,16,2,12)
 assert torch.equal(x,x2) and pin['basis_SHA256']==pin2['basis_SHA256'] and pin['mean_SHA256']==pin2['mean_SHA256']
 assert not torch.equal(v,v2) and pin['orthogonality_max_abs']<2e-4
 return dict(status='PASS',VAL_changes_cannot_change_TRAIN_projection=True,TRAIN_only_mean_and_basis=True,nested_dimensions=True,whitening=False)
