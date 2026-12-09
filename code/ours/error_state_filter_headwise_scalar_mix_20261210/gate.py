"""Compare optimized scalar mixing and detached recurrence to explicit autograd."""
import torch
from state_model import StateModel, native_kernel, torch_filter

def check():
    torch.manual_seed(42)
    net=StateModel(13).to(device='cuda',dtype=torch.float64)
    assert native_kernel() is not None
    assert sum(p.numel() for p in StateModel(5120).parameters())==15555
    torch.testing.assert_close(net.layer_logits.softmax(1),torch.full_like(net.layer_logits,1/64))
    with torch.no_grad():
        net.mean.normal_();net.scale.uniform_(0.2,3);net.layer_logits.normal_()
    x=torch.randn(9,64,13,device='cuda',dtype=torch.float64)
    lengths=(6,1,2)
    probs=net.forward_batch_events(x,lengths)
    norm=(x-net.mean[None,:,None])/net.scale[None,:,None]
    heads=(net.step,net.recovery,net.reentry)
    direct=torch.cat([h((norm*net.layer_logits[i].softmax(0)[None,:,None]).sum(1)) for i,h in enumerate(heads)],dim=-1)
    ref=torch_filter(direct,lengths)
    torch.testing.assert_close(probs,ref)
    params=tuple(net.parameters())
    dy=torch.randn_like(ref)
    expected=torch.autograd.grad((ref*dy).sum(),params)
    actual=torch.autograd.grad((probs*dy).sum(),params,retain_graph=True)
    for a,b in zip(actual,expected):
        torch.testing.assert_close(a,b)
    g=torch.autograd.grad(probs[:,1].sum(),net.layer_logits)[0]
    assert g[0].count_nonzero()==0 and g[1].norm()>0 and g[2].norm()>0
    torch.testing.assert_close(probs[[0,6,7],0],probs[[0,6,7],1])
    print('PASS scalar mixtures, exact gradient paths, trajectory reset, 15555 trainable parameters',flush=True)

if __name__=='__main__':check()

