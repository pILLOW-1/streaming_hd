"""Synthetic gate: remove scalar synchronization without changing Adam updates."""
import worker as w
import torch,numpy as np,time,copy,json
def main():
 w.m.setup();torch.manual_seed(42)
 x=torch.randn(1027,10240,device='cuda');labels=torch.arange(1027,device='cuda')%3
 base=w.model().cuda();initial=copy.deepcopy(base.state_dict());states=[];losses=[];timings=[]
 for mode in ['original','async']:
  net=w.model().cuda();net.load_state_dict(initial);opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001)
  torch.cuda.synchronize();start=time.time();total=0. if mode=='original'else torch.zeros((),device='cuda',dtype=torch.float64);finite=torch.ones((),device='cuda',dtype=torch.bool)
  for epoch in range(3):
   for begin in range(0,1027,256):
    index=torch.arange(begin,min(begin+256,1027),device='cuda');opt.zero_grad(set_to_none=True);loss=torch.nn.functional.nll_loss(net(x[index]),labels[index]);loss.backward()
    if mode=='original':assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
    else:
     for p in net.parameters():assert p.grad is not None;finite.logical_and_(torch.isfinite(p.grad).all())
    opt.step()
    if mode=='original':total+=float(loss.detach())*len(index)
    else:total.add_(loss.detach().double()*len(index))
  assert bool(finite.item());torch.cuda.synchronize();timings.append(time.time()-start);states.append((copy.deepcopy(net.state_dict()),copy.deepcopy(opt.state_dict())));losses.append(float(total))
 def equal(a,b):
  if torch.is_tensor(a):return torch.equal(a,b)
  if isinstance(a,dict):return a.keys()==b.keys()and all(equal(a[k],b[k])for k in a)
  if isinstance(a,(tuple,list)):return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
  return a==b
 assert equal(states[0],states[1])and losses[0]==losses[1]
 w.write(w.ROOT/'reports/ASYNC_SYNTHETIC_GATE.json',dict(status='PASS',synthetic_only=True,actual_original_model=True,exact_Adam_parameters_and_state=True,exact_loss_sum=True,scientific_replay_calls=0,timings_seconds=timings))
 print('ASYNC_EXACT_UPDATE_GATE_PASS',flush=True)
if __name__=='__main__':main()
