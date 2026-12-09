"""Verify initial matched outputs, mask semantics, and separate scoring-row gradients."""
import torch
from pool_v3 import Detector as Control
from three_pools import Detector, gate_file
from state_model import marginal_bce

def gate(device):
    torch.manual_seed(42); control=Control(48).to(device)
    torch.manual_seed(42); trial=Detector(48).to(device)
    assert sum(p.numel()for p in trial.parameters())-sum(p.numel()for p in control.parameters())==514
    t=torch.randn(41,48,device=device).to(torch.bfloat16)
    lengths=[3,14,6,2,16]
    control.eval();trial.eval()
    e=control.pool(t,lengths)
    views=trial.pool(t,lengths)
    for v in views:torch.testing.assert_close(v,e,rtol=2e-5,atol=1e-6)
    base=control.forward_batch_events(e,[2,3])
    events=trial.forward_batch_events(views,[2,3])
    torch.testing.assert_close(events,base,rtol=2e-5,atol=1e-6)
    trial.train()
    p=trial.forward_batch_events(trial.pool(t,lengths),[2,3])
    weight=trial.token_scorer[-1].weight
    gs=torch.autograd.grad(p[:,0].sum(),weight,retain_graph=True)[0]
    gp,stepgrad=torch.autograd.grad(p[:,1].sum(),(weight,trial.step.weight))
    assert gs[0].abs().max()>0 and gs[1:].abs().max()==0
    assert gp[0].abs().max()==0 and all(v.abs().max()>0 for v in gp[1:])
    assert stepgrad.abs().max()==0 and trial.token_scorer[1].num_batches_tracked.item()==1
    print('Three pooling rows, matched initial outputs, isolated branch gradients and single BN update passed',flush=True)
    import copy
    # The explicit three-vector form remains available on hardware that misses tolerances.
    for width in (48, 5120):
        torch.manual_seed(42)
        ref = Detector(width).to(device)
        with torch.no_grad():
            ref.token_scorer[-1].weight[1:].add_(torch.randn_like(ref.token_scorer[-1].weight[1:])*.02)
        other = copy.deepcopy(ref)
        sizes = [17, 137, 1, 93, 3]
        x = torch.randn(sum(sizes),width,device=device).bfloat16()
        preds = []
        for net, contracted in [(ref,False),(other,True)]:
            torch.manual_seed(193)
            probs = net.tokenwise_events(x,sizes,[2,3]) if contracted else net.forward_batch_events(net.pool(x,sizes),[2,3])
            loss = marginal_bce(probs[:,:2],torch.tensor([0,1,0,0,1]),torch.tensor([0,1,0,1,1]))
            loss.backward()
            preds.append([probs.detach(), loss.detach(), *[p.grad for p in net.parameters()], *net.buffers()])
        try:
            for a,b in zip(*preds):
                torch.testing.assert_close(a,b,rtol=5e-4,atol=1e-5)
            for net in (ref,other):
                torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001).step()
            for a,b in zip(ref.parameters(),other.parameters()):
                torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-4)
        except AssertionError as exc:
            if device=='cuda':
                gate_file.unlink(missing_ok=True)
            print('Using explicit three-pool implementation.',str(exc)[:400],flush=True)
            return
    if device=='cuda':
        gate_file.touch()
    print('Tokenwise linear-head contraction matched forward, backward, BN and Adam.',flush=True)

if __name__=='__main__':gate('cuda' if torch.cuda.is_available() else 'cpu')
