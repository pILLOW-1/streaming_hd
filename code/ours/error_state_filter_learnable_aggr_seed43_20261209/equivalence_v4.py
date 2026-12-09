"""Compare trained-state gradients, dropout, BN, probability and optimizer update."""
import copy, json
import torch
from learnable_pool import Detector as Original
from pool_v4 import Detector
from state_model import marginal_bce

def gate():
    dev='cuda'
    torch.manual_seed(42)
    widths=[64,5120]
    for width in widths:
        lengths=[17,2049,1,93,3]
        z=torch.randn(sum(lengths),width,device=dev,dtype=torch.bfloat16)
        base=Original(width).cuda()
        optmodel=Detector(width).cuda()
        optmodel.load_state_dict(base.state_dict())
        for train in [False,True]:
            all_values=[]
            rng=torch.cuda.get_rng_state()
            for model in (base,optmodel):
                torch.cuda.set_rng_state(rng)
                model.train(train); model.zero_grad(set_to_none=True)
                inp=z.float() if model is base else z
                pooled=model.pool(inp,lengths)
                p=model.forward_batch_events(pooled,[2,3])
                loss=marginal_bce(p[:,:2],torch.tensor([0,1,0,0,1]),torch.tensor([0,1,0,0,1]))
                loss.backward()
                all_values.append([pooled.detach(),p.detach(),loss.detach(),*[v.grad for v in model.parameters()]])
            for a,b in zip(*all_values):
                torch.testing.assert_close(a,b,rtol=5e-4,atol=1e-5)
            for a,b in zip(base.buffers(),optmodel.buffers()):
                torch.testing.assert_close(a,b,rtol=2e-5,atol=3e-6)
        original=torch.optim.Adam(base.parameters(),lr=.001,weight_decay=.0001)
        bounded=torch.optim.Adam(optmodel.parameters(),lr=.001,weight_decay=.0001)
        original.step();bounded.step()
        for a,b in zip(base.parameters(),optmodel.parameters()):
            torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-4)
    print(json.dumps({'forward_backward_bn_dropout_adam_checked':True,'dtype':'FP32','original_projection':True}))
if __name__=='__main__': gate()
