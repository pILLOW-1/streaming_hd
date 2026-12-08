"""Exercise recovery, causality, independent task gradients and zero initialization."""
import argparse
import os
import sys
from pathlib import Path

def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    sys.path.insert(0,str(args.reference.resolve()))
    import torch
    from state_model import StateModel as Original
    from token_model import StateModel,past_sources
    torch.manual_seed(72)
    torch.use_deterministic_algorithms(True)
    width=18
    lengths=(5,1,6)
    old=Original(width).to(args.device)
    model=StateModel(width).to(args.device)
    model.load_parent(old.state_dict())
    e=torch.randn(sum(lengths),width,device=args.device)
    end=torch.randn_like(e)
    tok=torch.randn(len(e),8,19,device=args.device)
    mask=torch.ones(len(e),8,device=args.device)
    mask[:,5:]=0
    x=torch.cat((e,end,tok.flatten(1),mask),dim=1)
    f=lambda: model.forward_batch_events(x,lengths)
    torch.testing.assert_close(f(),old.forward_batch_events(e,lengths),rtol=0,atol=0)
    with torch.no_grad():
        for last in (model.endpoint,model.step_tokens.read,model.prefix_tokens.read):
            last.weight.normal_(0,.04)
    expected=f().detach()
    altered=x.clone()
    altered[6:,:-8]+=2
    torch.testing.assert_close(model.forward_batch_events(altered,lengths)[:6],expected[:6],rtol=0,atol=0)
    altered=x.clone()
    altered[3:5,:-8]+=8
    z=model.forward_batch_events(altered,lengths)
    torch.testing.assert_close(z[:3],expected[:3],rtol=0,atol=0)
    torch.testing.assert_close(z[5:],expected[5:],rtol=0,atol=0)
    altered=x.clone()
    altered[:,2*width+5*19:2*width+8*19]=200
    torch.testing.assert_close(model.forward_batch_events(altered,lengths),expected)
    idx=past_sources(torch.arange(12,device=args.device,dtype=torch.float32),(5,1,6)).cpu().tolist()
    assert idx[4]==[3,2,1,0] and idx[5]==idx[6]==[-1]*4 and idx[9]==[8,7,6,-1]
    f()[:,1].sum().backward()
    for name,p in model.named_parameters():
        if name.startswith(("step.","step_tokens.","endpoint.")):
            assert p.grad is None or p.grad.count_nonzero()==0, name
    assert model.prefix_tokens.read.weight.grad.abs().sum()>0
    model.zero_grad(set_to_none=True)
    f()[:,0].sum().backward()
    assert model.endpoint.weight.grad.abs().sum()>0 and model.step_tokens.read.weight.grad.abs().sum()>0
    for p in model.prefix_tokens.parameters():
        assert p.grad is None or p.grad.count_nonzero()==0
    print("PASS: exact initialization, causal sources, trajectory reset, padding invariance and split gradients")

if __name__=="__main__":
    main()
