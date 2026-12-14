import torch
from state_model import Interval,native_kernel,StateModel
assert native_kernel() is not None
torch.manual_seed(42)
def reference(z,lens,gold):
    terms=[[] for _ in range(6)]
    for a,y in zip(z.split(lens),gold.split(lens)):
        q,r,h=a.sigmoid().unbind(1)
        q=q.detach()
        b=1-q
        zero=q*0
        T=torch.stack((b,q,zero,zero,1-b*r,b*r,zero,q+b*h,b*(1-h)),1).view(-1,3,3)
        first=False
        for s,c in enumerate(y.tolist()):
            first=first or bool(c)
            if not first:continue
            for k,d in enumerate((1,2,4,8,16,32)):
                if s+d>=len(y):break
                M=torch.eye(3,dtype=z.dtype,device=z.device)
                for j in range(s+1,s+d+1):M=M@T[j]
                terms[k].append(-M[2-int(c),2-int(y[s+d])].log())
    valid=[torch.stack(x).mean() for x in terms if x]
    return torch.stack(valid).mean() if valid else z.sum()*0
for lens in [(2,1),(1,7,3),(39,5,1,18)]:
    z=torch.randn(sum(lens),3,device='cuda',dtype=torch.double,requires_grad=True)
    y=torch.randint(2,(len(z),),device='cuda').double()
    if sum(lens)==3:y.zero_()
    ref=reference(z,lens,y)
    loss=Interval.apply(z,lens,y)
    torch.testing.assert_close(loss,ref,rtol=1e-9,atol=1e-11)
    g=torch.autograd.grad(loss,z)[0]
    assert not torch.count_nonzero(g[:,0])
    torch.testing.assert_close(g,torch.autograd.grad(ref,z)[0],rtol=1e-8,atol=1e-11)
model=StateModel(7).cuda()
x=torch.randn(sum(lens),7,device='cuda')
out,loss=model.forward_batch_events(x,lens,interval_targets=y)
torch.testing.assert_close(out,model.forward_batch_events(x,lens))
loss.backward()
assert model.step.weight.grad.abs().max()==0
assert all(head.weight.grad.norm()>0 for head in [model.recovery,model.reentry])
print('INTERVAL_MATRIX_AND_GRADIENT_PASS')