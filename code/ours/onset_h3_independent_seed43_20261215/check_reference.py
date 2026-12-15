"""Compare the causal H3 accumulator to explicit enumeration on synthetic steps."""
import math, random, json, pathlib
random.seed(42)
for n in [1,2,3,10,90]:
 for mode in ['random','zero','one']:
  x=[random.uniform(-1,1) for _ in range(n)]
  q=[random.random() if mode=='random' else float(mode=='one') for _ in x]
  mean=x[0];a=r=m=0.
  for t in range(1,n):
   explicit=0.
   for j in range(1,t):
    v=x[j]
    for i in range(j+1,t):v=.75*v+.25*x[i]
    explicit+=q[j]*math.prod(1-u for u in q[j+1:t])*(v-sum(x[:j])/j)
   assert abs(explicit-(r-a))<1e-11
   a=(1-q[t])*a+q[t]*mean
   r=(1-q[t])*(.75*r+.25*m*x[t])+q[t]*x[t]
   m=(1-q[t])*m+q[t]
   mean+=(x[t]-mean)/(t+1)
cfg=json.loads(pathlib.Path('config.json').read_text())
assert cfg['candidates']==list(range(1,65))
print('H3 reference check passed for 15 synthetic sequences,',len(cfg['domains'])*len(cfg['variants'])*len(cfg['candidates']),'planned fits')
