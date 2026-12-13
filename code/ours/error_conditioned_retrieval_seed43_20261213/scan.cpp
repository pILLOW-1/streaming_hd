#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
constexpr int D=32;
using F=float;
struct State {double p,w; F u[D],v[D];};
struct Cache { State before; double q,r,e,a,b,c,d,p,w; F x[D],y[D],u[D],v[D];};
static double sig(double z){return 1/(1+exp(-z));}
static F dot(const F*a,const F*b){F v=0;for(int j=0;j<D;j++)v+=a[j]*b[j];return v;}
static F head(const F*u,const F*z,const F*t){
 F a=0;for(int j=0;j<D;j++)a+=t[j]*u[j]+t[D+j]*z[j]+t[2*D+j]*u[j]*z[j]+t[3*D+j]*abs(u[j]-z[j]);return a;
}
static void readkey(const F*u,const F*K,F*z,int n,F*att){
 F m=-1e30;for(int i=0;i<n;i++){att[i]=5*dot(u,K+D*i);m=max(m,att[i]);}
 F s=0;for(int i=0;i<n;i++){att[i]=exp(att[i]-m);s+=att[i];}
 for(int i=0;i<n;i++){att[i]/=s;for(int j=0;j<D;j++)z[j]+=att[i]*K[i*D+j];}
}
static void back(F g,const F*u,const F*z,const F*t,F*dt,F*du,const F*K,F*dK,int n,F*att,F*dV){
 F dz[D];
 for(int j=0;j<D;j++){
  F sign=(u[j]>z[j])-(u[j]<z[j]);
  du[j]+=g*(t[j]+t[2*D+j]*z[j]+sign*t[3*D+j]);
  dz[j]=g*(t[D+j]+t[2*D+j]*u[j]-sign*t[3*D+j]);
  dt[j]+=g*u[j];dt[D+j]+=g*z[j];dt[2*D+j]+=g*u[j]*z[j];dt[3*D+j]+=g*abs(u[j]-z[j]);
 }
 if(!n){for(int j=0;j<D;j++)dV[j]+=dz[j];return;}
 F mid=dot(z,dz);
 for(int i=0;i<n;i++){
  F h=att[i]*5*(dot(K+i*D,dz)-mid);
  for(int j=0;j<D;j++){du[j]+=h*K[i*D+j];dK[i*D+j]+=att[i]*dz[j]+h*u[j];}
 }
}
extern "C" void scan(int N,const int*starts,const int*offset,const F*L,const F*V,const F*K,const F*T,F*O,F*M,const F*G,F*dL,F*dV,F*dK,F*dT){
 vector<Cache> buf(N); vector<F> att(offset[N]*2);
 State s{};
 for(int i=0;i<N;i++){
  if(starts[i])s=State{};
  auto& t=buf[i];t.before=s;int k=offset[i],n=offset[i+1]-k;
  if(n){readkey(s.u,K+k*D,t.x,n,att.data()+2*k);readkey(s.v,K+k*D,t.y,n,att.data()+2*k+n);}
  else{copy_n(V+D*i,D,t.x);copy_n(V+D*i,D,t.y);}
  F score=head(s.u,t.x,T);
  double q=t.q=sig(L[i*3]),r=t.r=sig(L[i*3+1]+score),e=t.e=sig(L[i*3+2]+head(s.v,t.y,T+4*D));
  t.a=(1-q)*s.p*(1-r);t.b=(1-q)*s.w*e;t.c=(1-q)*s.p*r;t.d=(1-q)*s.w*(1-e);
  t.p=q+t.a+t.b;t.w=t.c+t.d;
  O[4*i]=q;O[4*i+1]=t.p;O[4*i+2]=r;O[4*i+3]=score;
  M[33*i]=s.p;
  for(int j=0;j<D;j++){
   M[33*i+1+j]=s.u[j];
   t.u[j]=(q*V[i*D+j]+t.a*s.u[j]+t.b*s.v[j])/(t.p+1e-8);
   t.v[j]=(t.c*s.u[j]+t.d*s.v[j])/(t.w+1e-8);
   s.u[j]=t.u[j];s.v[j]=t.v[j];
  }
  s.p=t.p;s.w=t.w;
 }
 if(!G)return;
 State g{};
 for(int i=N-1;i>=0;i--){
  auto& t=buf[i];auto& l=t.before;int k=offset[i],n=offset[i+1]-k;
  double q=t.q,r=t.r,e=t.e;
  double a=g.p+G[4*i+1],b=a,c=g.w,d=c;
  State h{};
  for(int j=0;j<D;j++){
   double x=g.u[j]/(t.p+1e-8),y=g.v[j]/(t.w+1e-8);
   a+=x*(l.u[j]-t.u[j]);b+=x*(l.v[j]-t.u[j]);c+=y*(l.u[j]-t.v[j]);d+=y*(l.v[j]-t.v[j]);
   h.u[j]=t.a*x+t.c*y;h.v[j]=t.b*x+t.d*y;dV[i*D+j]=q*x;
  }
  h.p=(1-q)*((1-r)*a+r*c);h.w=(1-q)*(e*b+(1-e)*d);
  dL[3*i]=G[4*i]*q*(1-q);
  F gr=dL[3*i+1]=((1-q)*l.p*(c-a)+G[4*i+2])*r*(1-r);
  F ge=dL[3*i+2]=(1-q)*l.w*(b-d)*e*(1-e);
  back(gr+G[4*i+3],l.u,t.x,T,dT,h.u,K+k*D,dK+k*D,n,att.data()+2*k,dV+D*i);
  back(ge,l.v,t.y,T+4*D,dT+4*D,h.v,K+k*D,dK+k*D,n,att.data()+2*k+n,dV+D*i);
  g=starts[i]?State{}:h;
 }
}
