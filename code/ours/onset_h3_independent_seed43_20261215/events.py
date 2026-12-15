import torch, numpy as np, ctypes, functools
import state_model as sm
from torch import nn
from torch.nn import functional as F
from state_model import StateModel,_NativeFilter
sm._SOURCE+=r"""
extern "C" void hc(int n,const long long *lens,const double *z,double *s,double *d,const double *g,double *dz){
 for(int l=0,i=0;l<n;l++){
  int b=i, end=b+lens[l];
  for(;i<end;i++){
   if(i==b)continue;
   const double *x=z+5*i,*p=s+5*(i-1);double *o=s+5*i;
   double h=x[0],a=1-h;
   o[0]=a*p[0]+h;
   for(int j=1;j<=2;j++){
    d[i*2+j-1]=p[j]-p[j+2];
    o[j]=a*(.75*p[j]+.25*p[0]*x[j])+h*x[j];
    o[j+2]=a*p[j+2]+h*x[j+2];
   }
  }
  if(!g)continue;
  double v[5]={};
  for(int t=end-1;t>b;--t){
    const double *x=z+5*t,*p=s+5*(t-1); double *y=dz+5*t;
    double h=x[0],a=1-h;
    y[0]=v[0]*(1-p[0]);v[0]*=a;
    for(int j=1;j<=2;j++){
     double u=g[2*t+j-1];
     y[0]+=v[j]*(x[j]-.75*p[j]-.25*p[0]*x[j])+v[j+2]*(x[j+2]-p[j+2]);
     y[j]=v[j]*(a*.25*p[0]+h);y[j+2]=v[j+2]*h;
     v[0]+=v[j]*a*.25*x[j];
     v[j]=v[j]*a*.75+u;v[j+2]=v[j+2]*a-u;
    }
  }
 }
}
"""
def scan(l,z,s,d,g=None,y=None):
 f=sm.native_kernel().hc;f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6;f.restype=None
 f(len(l),*[None if a is None else a.ctypes.data for a in (l,z,s,d,g,y)])
class History(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,l):
  z=x.detach().cpu().double().contiguous().numpy();s=np.zeros_like(z);d=np.zeros((len(z),2))
  l=np.array(l,np.int64);scan(l,z,s,d);ctx.data1=l,z,s,d
  return torch.from_numpy(d).to(x)
 @staticmethod
 def backward(ctx,g):
  y=np.zeros_like(ctx.data1[1]);scan(*ctx.data1,g.cpu().double().contiguous().numpy(),y)
  return torch.from_numpy(y).to(g),None
def prepare(rows,q=None):
 out=[]
 for x in rows:
  m=torch.zeros_like(x);m[1:]=x[:-1].cumsum(0)/torch.arange(1,len(x),device=x.device)[:,None]
  out.append((x,m))
 return out
def block(rows,ids):
 z=[rows[i] for i in ids]
 return torch.cat([x for x,m in z]),torch.cat([m for x,m in z]),tuple(len(x) for x,m in z)
class Events(nn.Module):
 def __init__(self,k,width=5120):
  super().__init__();self.k=k
  self.net=StateModel(width)
  self.u=nn.Parameter(torch.zeros(2,width));self.v=nn.Parameter(torch.zeros(2,width))
 def forward(self,b,q=None):
  x,m,l=b
  h=self.net
  z=h.step(x);prob=z.sigmoid()
  a=torch.cat([h.recovery(x),h.reentry(x)],1)+F.linear(m,self.u)
  s=History.apply(torch.cat([prob if self.k=='J2' else prob.detach(),F.linear(x,self.v),F.linear(m,self.v)],1),l)
  return _NativeFilter.apply(torch.cat([z,a+s],1),l)[:,:2]
def gate():
 torch.manual_seed(42)
 l=(1,5,7);x=torch.randn(13,5,dtype=torch.double,requires_grad=True)
 assert torch.autograd.gradcheck(lambda a:History.apply(a,l),(x,))
 rows=[torch.randn(i,6,dtype=torch.double) for i in l];b=block(prepare(rows),range(3))
 a=Events('J1',6).double();a.v.data.normal_(0,.15);a.u.data.normal_(0,.1)
 c=Events('J2',6).double();c.load_state_dict(a.state_dict())
 out=a(b);torch.testing.assert_close(out,c(b))
 out[:,1].sum().backward();c(b)[:,1].sum().backward()
 assert not a.net.step.weight.grad.abs().max() and c.net.step.weight.grad.abs().max()>1e-10
 torch.testing.assert_close(a.v.grad,c.v.grad)
 for x in rows:
  q=c.net.step(x).sigmoid().flatten();m=prepare([x])[0][1]
  z=History.apply(torch.cat([q[:,None],x@c.v.T,m@c.v.T],1),(len(x),))
  for t in range(len(x)):
   d=x.new_zeros(6)
   for j in range(1,t):
    w=x[j]
    for y in x[j+1:t]:w=.75*w+.25*y
    d=d+q[j]*(1-q[j+1:t]).prod()*(w-m[j])
   torch.testing.assert_close(z[t],c.v@d)
 print('GATE PASS',flush=True)
