import torch
from state_model import StateModel, _NativeFilter, reference, native_kernel
torch.manual_seed(42)
assert native_kernel() is not None
for arm in ['E1','E2','E3']:
    model=StateModel(7,arm).cuda().double()
    if arm=='E3':model.theta.data.fill_(-.67)
    x=torch.randn(37,7,device='cuda',dtype=torch.double)
    lengths=(1,7,24,5)
    z=torch.cat((model.step(x),model.recovery(x),model.reentry(x),model.alpha().expand(len(x),1)),1)
    target=reference(z,lengths)
    result=model.forward_batch_events(x,lengths)
    torch.testing.assert_close(result,target,rtol=1e-9,atol=1e-11)
    v=torch.randn_like(result)
    for a,b in zip(*(torch.autograd.grad((u*v).sum(),tuple(model.parameters()),retain_graph=True) for u in [result,target])):
        torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
    assert torch.autograd.grad(result[:,1].sum(),model.step.weight)[0].abs().max()==0
    if arm=='E1':
        for seq in result.split(lengths):
            p=w=0.
            for q,y,r,h in seq.detach().cpu().tolist():
                p,w=q+(1-q)*(p*(1-r)+.05*h*w),(1-q)*(p*r+w*(1-.05*h))
                assert abs(p-y)<1e-10 and p+w<=1+1e-10
print('THREE_ARM_TEST_PASS')
