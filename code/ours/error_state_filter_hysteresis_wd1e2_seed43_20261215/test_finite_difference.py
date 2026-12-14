import math, random
random.seed(43)
sig=lambda x:1/(1+math.exp(-x))
def run(z,back=False):
 p=m=gp=0.
 y=0.;hist=[]
 for i,(q,b,c) in enumerate(z):
  l,v=sig(b),sig(c)
  u=l+(1-l)*v
  hist.append((p,m,q,l,u,v))
  x=q+(1-q)*m*min(u,max(l,p/m if m else 0))
  p=q+(1-q)*max(l*m,min(p,u*m))
  m=q+(1-q)*m
  assert abs(p-x)<1e-12 and q<=p<=m+1e-14
  y+=p*weights[i]
 if not back:return y
 grad=[]
 for i in reversed(range(len(z))):
  p,m,q,l,u,v=hist[i]
  a=(gp+weights[i])*(1-q)
  dl=a*m*(p<m*l);du=a*m*(p>m*u)
  grad.append([dl*l*(1-l)+du*l*(1-u),du*(1-u)*v])
  gp=a if m*l<=p<=m*u else 0
 return grad[::-1]
mx=0;count=0
for n in [1,2,4,8,16,32,64]:
 for rep in range(5):
  weights=[random.uniform(-1,1) for _ in range(n)]
  z=[[random.random(),random.gauss(0,2),random.gauss(0,2)] for _ in range(n)]
  grad=run(z,True)
  for i in range(n):
   for j in [1,2]:
    eps=1e-5;b=z[i][j];z[i][j]=b+eps;hi=run(z);z[i][j]=b-eps;lo=run(z);z[i][j]=b
    mx=max(mx,abs((hi-lo)/(2*eps)-grad[i][j-1]));count+=1
assert mx<1e-7
print(count,mx)
