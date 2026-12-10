"""Optional label-free FP32 Delta v2 evaluation. Run --gate on each CUDA target before use."""
import argparse
import json
from itertools import accumulate

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _duration(age, weights):
        coord = tl.minimum(tl.log2(1. + age), 4.)
        i = coord.to(tl.int32)
        fraction = coord - i
        a = tl.load(weights + i)
        b = tl.load(weights + tl.minimum(i + 1, 4))
        return (1. - fraction) * a + fraction * b

    @triton.jit
    def _relation(key, memory, w0, w1, w2):
        norm = tl.sqrt(tl.sum(memory * memory, 0))
        direction = tl.div_rn(memory, tl.maximum(norm, 1.e-8))
        dot = (tl.sum(direction * w0, 0) + tl.sum(key * direction * w1, 0)
               + tl.sum(tl.abs(key - direction) * w2, 0))
        return tl.where(norm > 1.e-8, dot, 0.)

    @triton.jit
    def _scan(Logits, BaseEvents, Keys, Offsets, AgeRho, AgeEta,
              RelRho, RelEta, Out, AGE: tl.constexpr, CONTENT: tl.constexpr,
              DIAG: tl.constexpr):
        row = tl.program_id(0)
        start = tl.load(Offsets + row)
        end = tl.load(Offsets + row + 1)
        d = tl.arange(0, 32)
        if CONTENT:
            ur0 = tl.load(RelRho + d)
            ur1 = tl.load(RelRho + 32 + d)
            ur2 = tl.load(RelRho + 64 + d)
            ue0 = tl.load(RelEta + d)
            ue1 = tl.load(RelEta + 32 + d)
            ue2 = tl.load(RelEta + 64 + d)
        m = tl.full((32,), 0., tl.float32)
        n = tl.full((32,), 0., tl.float32)
        p, w, a, r = 0., 0., 0., 0.
        for t in range(start, end):
            # Base events use PyTorch sigmoid, including the unchanged Step head.
            q = tl.load(BaseEvents + t * 3)
            hr, he = 0., 0.
            if AGE:
                hr = _duration(a, AgeRho)
                he = _duration(r, AgeEta)
            if CONTENT:
                k = tl.load(Keys + t * 32 + d)
                hr += _relation(k, m, ur0, ur1, ur2)
                he += _relation(k, n, ue0, ue1, ue2)
            rho = tl.sigmoid(tl.load(Logits + t * 3 + 1) + tl.where(p > 0., hr, 0.))
            eta = tl.sigmoid(tl.load(Logits + t * 3 + 2) + tl.where(w > 0., he, 0.))
            ru = (1. - q) * p
            rr = (1. - q) * w
            stay = ru * (1. - rho)
            reenter = rr * eta
            repair = ru * rho
            remain = rr * (1. - eta)
            next_p = q + stay + reenter
            next_w = repair + remain
            pu = tl.where(next_p > 0., next_p, 1.)
            pr = tl.where(next_w > 0., next_w, 1.)
            if DIAG:
                base = Out + 10 * t
                tl.store(base + 4, a)
                tl.store(base + 5, r)
                tl.store(base + 6, p)
                tl.store(base + 7, w)
                tl.store(base + 8, tl.load(BaseEvents + t * 3 + 1))
                tl.store(base + 9, tl.load(BaseEvents + t * 3 + 2))
            else:
                base = Out + 4 * t
            # Divisions precede multiplications just as in the PyTorch reference.
            if CONTENT:
                m_new = tl.div_rn(q, pu) * k + tl.div_rn(stay, pu) * m + tl.div_rn(reenter, pu) * n
                n_new = tl.div_rn(repair, pr) * m + tl.div_rn(remain, pr) * n
                m, n = m_new, n_new
            if AGE or DIAG:
                a = tl.div_rn(stay, pu) * (a + 1.)
                r = tl.div_rn(remain, pr) * (r + 1.)
            p, w = tl.minimum(next_p, 1.), tl.minimum(next_w, 1.)
            tl.store(base, q)
            tl.store(base + 1, p)
            tl.store(base + 2, rho)
            tl.store(base + 3, eta)


def predict_batch_events(net, e, lengths, diagnostics=False, *, require_triton=False):
    """Drop-in free-running evaluation; the reference handles CPU/grad-enabled calls."""
    fast = (triton is not None and e.is_cuda and e.dtype == torch.float32 and
            not net.training and not torch.is_grad_enabled() and not torch.is_autocast_enabled())
    if not fast:
        if require_triton:
            raise RuntimeError('Strict fast evaluation requires Triton, FP32 CUDA, eval mode, and disabled gradients/autocast')
        return type(net).forward_batch_events(net, e, lengths, diagnostics)
    lengths = tuple(map(int, lengths))
    if e.ndim != 2 or not lengths or min(lengths) < 1 or sum(lengths) != len(e):
        raise ValueError('Expected complete retained trajectories and their step features')
    # Match reference GEMM shapes. Only the small projected arrays are packed.
    padded = pad_sequence(e.split(lengths), batch_first=True)
    def pack(values):
        return torch.cat([row[:n] for row, n in zip(values, lengths)]).contiguous()
    logits = pack(torch.cat((net.step(padded), net.recovery(padded), net.reentry(padded)), dim=-1))
    keys = (pack(F.normalize(net.projection((padded - net.mu) / net.sigma), dim=-1, eps=1e-8))
            if net.use_content else logits)
    offsets = torch.tensor([0, *accumulate(lengths)], device=e.device, dtype=torch.int32)
    out = logits.new_empty((len(e), 10 if diagnostics else 4))
    _scan[(len(lengths),)](
        logits, logits.sigmoid(), keys, offsets, getattr(net, 'age_rho', logits),
        getattr(net, 'age_eta', logits), getattr(net, 'relation_rho', logits),
        getattr(net, 'relation_eta', logits), out, net.use_age, net.use_content,
        diagnostics, num_warps=1, enable_fp_fusion=False)
    return out


@torch.inference_mode()
def gate():
    """Compare all output columns and synthetic rankings against independent PyTorch rollout."""
    from state_model import StateModel
    if not torch.cuda.is_available() or triton is None:
        raise RuntimeError('CUDA/Triton admission requires the actual CUDA target')
    device = torch.device('cuda')
    errors, rank_differences = {}, {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(942)
        lengths = [1, 32, 7, 137, 2, 309, 63]
        features = torch.randn(sum(lengths), 47, device=device)
        for arm in ('age', 'content', 'both'):
            net = StateModel(47, variant=arm).to(device).eval()
            for name, param in net.named_parameters():
                if name.startswith(('age_', 'relation_')):
                    param.normal_(std=.18)
            actual = predict_batch_events(net, features, lengths, True, require_triton=True)
            reference = net.forward_batch_events(features, lengths, True)
            torch.testing.assert_close(actual[:, :4], reference[:, :4], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(actual[:, 4:], reference[:, 4:], rtol=3e-5, atol=8e-6)
            short = predict_batch_events(net, features, lengths, False, require_triton=True)
            torch.testing.assert_close(short, actual[:, :4], rtol=0., atol=0.)
            errors[arm] = (actual-reference).abs().amax(dim=0).tolist()
            # Verify ordering of synthetic scores beyond the admitted FP tolerance.
            for column in (0,1,2,3):
                order = reference[:, column].argsort()
                x = reference[order, column].diff()
                y = actual[order, column].diff()
                robust = x > 5e-6
                if (y[robust] <= 0).any():
                    raise AssertionError('Fast evaluation changed a resolved ordering')
                rank_differences[f'{arm}_{column}'] = int((y < 0).sum().item())
    return dict(device=torch.cuda.get_device_name(), triton=triton.__version__,
                maximum_absolute_errors=errors, adjacent_rank_inversions=rank_differences,
                source='synthetic', strict_cuda_path=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', required=True, action='store_true')
    parser.parse_args()
    print(json.dumps(gate()))
