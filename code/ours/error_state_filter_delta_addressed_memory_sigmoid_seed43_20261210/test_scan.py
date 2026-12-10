"""Compare the CUDA training operator with the direct CPU autograd formula."""
import torch
from state_model import StateModel


def check():
    torch.manual_seed(37)
    lengths = (1, 3, 19, 32)
    for scales in [(0.,-4.,-4.), (-.35,-.45,.7), (.2,1.,1.)]:
        ref = StateModel(17).double()
        with torch.no_grad():
            for param, val in zip((ref.gamma_q,ref.theta_rho,ref.theta_eta),scales):
                param.fill_(val)
        gpu = StateModel(17).cuda()
        gpu.load_state_dict(ref.state_dict())
        x = torch.randn(sum(lengths),17,dtype=torch.float64,requires_grad=True)
        u = x.detach().float().cuda().requires_grad_()
        want = ref.forward_batch_events(x,lengths)
        got = gpu.forward_batch_events(u,lengths)
        with torch.no_grad():
            diag = gpu.forward_batch_events(u,lengths,diagnostics=True)
            cpu_diag = ref.forward_batch_events(x,lengths,diagnostics=True)
            torch.testing.assert_close(diag.double().cpu(),cpu_diag,atol=5e-6,rtol=3e-5)
        weight = torch.randn_like(want)
        expected = torch.autograd.grad(want,(*ref.parameters(),x),weight)
        actual = torch.autograd.grad(got,(*gpu.parameters(),u),weight.to(got))
        torch.testing.assert_close(got.cpu().double(),want,atol=5e-6,rtol=3e-5)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a.cpu().double(),b,atol=6e-5,rtol=6e-4)
    print('PASS CUDA delta forward and all gradients against float64 reference',flush=True)


if __name__ == '__main__':
    check()
