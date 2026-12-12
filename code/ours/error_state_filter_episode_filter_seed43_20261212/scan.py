import ctypes,hashlib,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import torch,numpy as np
source=r"""
#include <cmath>
#include <vector>
#include <cstdint>
inline double sig(double x){return 1/(1+std::exp(-x));}
extern "C" void scan(int N,long long *lens,double *z,double *a,double *s,double *mem,double *rho,double *out,double *grad,double *dz,double *da,double *ds){
 int off=0; long long b=0;
 for(int n=0;n<N;n++){
  int L=lens[n];std::vector<double> m(L,0.);
  double p=0,w=0;
  if(!grad){
   for(int t=0;t<L;t++){
    int i=t+off;double I=0,h=0;
    for(int j=0;j<t;j++){
     long long y=b+t*L+j;
     I+=m[j]*sig(a[y]);mem[y]=m[j];
     rho[y]=sig(z[3*i+1]-s[0]*a[y]);
     h+=m[j]*rho[y];
    }
    double q=sig(z[3*i]-s[1]*I),eta=sig(z[3*i+2]);
    for(int j=0;j<t;j++) m[j]*=1-(1-q)*rho[b+t*L+j];
    m[t]=(1-p)*q+(1-q)*w*eta;
    p=q+(1-q)*(p-h+w*eta);
    w=(1-q)*(h+w*(1-eta));
    out[4*i]=q;out[4*i+1]=p;out[4*i+2]=w;out[4*i+3]=I;
   }
  }else{
   double gw=0;
   for(int t=L-1;t>=0;t--){
    int i=t+off;double q=out[4*i],eta=sig(z[3*i+2]),wo=t?out[4*i-2]:0;
    double gq=grad[4*i]*q*(1-q);
    dz[3*i]=gq;ds[1]-=gq*out[4*i+3];
    double gb=m[t]+grad[4*i+1];
    dz[3*i+2]=(gb-gw)*(1-q)*wo*eta*(1-eta);
    for(int j=0;j<t;j++){
     long long y=b+t*L+j; double r=rho[y],g=m[j]+grad[4*i+1];
     double dr=(gw-g)*(1-q)*mem[y]*r*(1-r);
     dz[3*i+1]+=dr;ds[0]-=dr*a[y];da[y]=-s[0]*dr;
     m[j]=g*(1-(1-q)*r)+gw*(1-q)*r-gb*q;
    }
    gw=(1-q)*(gb*eta+gw*(1-eta));
   }
  }
  off+=L;b+=L*L;
 }
}
"""
@lru_cache(None)
def lib():
 p=Path(tempfile.mkdtemp())
 (p/'scan.cpp').write_text(source)
 subprocess.run(['g++','-O3','-shared','-fPIC',str(p/'scan.cpp'),'-o',str(p/'scan.so')],check=True)
 f=ctypes.CDLL(str(p/'scan.so')).scan
 f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*11
 f.restype=None
 return f
def pack(x):return x.detach().to('cpu',torch.double).contiguous().numpy()
def ptr(*arr):return [a.ctypes.data for a in arr]
class Scan(torch.autograd.Function):
 @staticmethod
 def forward(ctx,z,a,s,l):
    ll=np.array(l,np.int64)
    assert sum(l)==len(z) and sum(i*i for i in l)==a.numel() and z.shape==(len(z),3) and s.numel()==2
    out=np.zeros((len(z),4))
    ctx.a=(ll,pack(z),pack(a),pack(s),np.empty(a.numel()),np.empty(a.numel()),out)
    ctx.device=z.device;ctx.dtype=z.dtype
    lib()(len(l),*ptr(*ctx.a),None,None,None,None)
    return torch.from_numpy(out[:,:2]).to(z)
 @staticmethod
 def backward(ctx,g):
    ll,z,a,s,*_=ctx.a
    result=[np.zeros_like(x) for x in (z,a,s)]
    up=pack(torch.nn.functional.pad(g,(0,2)))
    lib()(len(ll),*ptr(*ctx.a,up,*result))
    return *(torch.from_numpy(x).to(device=ctx.device,dtype=ctx.dtype) for x in result),None
def gate():
 from state_model import torch_filter
 ll=[1,4,6]
 z,a,s=[torch.randn(*shape,dtype=torch.double,requires_grad=True) for shape in [(11,3),(53,),(2,)]]
 torch.testing.assert_close(Scan.apply(z,a,s*0,ll),torch_filter(z,ll)[:,:2])
 ans=[];off=0
 for u in z.split(ll):
    l=len(u);v=a[off:off+l*l].reshape(l,l);off+=l*l
    m=z.new_empty(0);w=z.new_zeros(())
    for i,row in enumerate(u):
        x=v[i,:i];h=(m*x.sigmoid()).sum().detach()
        q=(row[0]-s[1]*h).sigmoid();g=q.detach()
        r=(row[1]-s[0]*x).sigmoid();e=row[2].sigmoid()
        birth=(1-m.sum())*g+(1-g)*w*e
        w=(1-g)*((m*r).sum()+w*(1-e))
        m=torch.cat((m*(1-(1-g)*r),birth[None]))
        ans.append(torch.stack([q,m.sum()]))
 out=Scan.apply(z,a,s,ll);ref=torch.stack(ans)
 torch.testing.assert_close(out,ref)
 t=torch.randn_like(out)
 for i,j in zip(*[torch.autograd.grad((v*t).sum(),(z,a,s)) for v in (out,ref)]):torch.testing.assert_close(i,j)
 print('PASS reduction, trajectory reset, forward, backward')
