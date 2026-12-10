"""Optional TRAIN backend. One optimizer update per original complete-trajectory batch."""

from itertools import accumulate

import numpy as np
import torch
from torch.nn import functional as F

from state_model import _predicted_prefix, log_age_basis, relation_features

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _prefix_fwd(Q, Rho, Eta, Off, State, Out):
        i = tl.program_id(0)
        begin, end = tl.load(Off+i), tl.load(Off+i+1)
        p, ever = 0., 0.
        for t in range(begin, end):
            q, rho, eta = tl.load(Q+t), tl.load(Rho+t), tl.load(Eta+t)
            keep = 1. - q
            b = q + keep * eta * ever
            a = keep * (1. - rho - eta)
            tl.store(State+3*t, p)
            tl.store(State+3*t+1, ever)
            p = b + a * p
            ever = q + keep * ever
            tl.store(State+3*t+2, p)
            tl.store(Out+t, tl.minimum(tl.maximum(p,0.),1.))

    @triton.jit
    def _prefix_bwd(Q, Rho, Eta, Off, State, Grad, DRho, DEta):
        i = tl.program_id(0)
        begin, end = tl.load(Off+i), tl.load(Off+i+1)
        carry = 0.
        for j in range(end-begin):
            t = end - j - 1
            p, ever, raw = tl.load(State+3*t), tl.load(State+3*t+1), tl.load(State+3*t+2)
            keep = 1. - tl.load(Q+t)
            adj = carry + tl.where((raw >= 0.) & (raw <= 1.),tl.load(Grad+t),0.)
            tl.store(DRho+t, -keep * p * adj)
            tl.store(DEta+t, keep * (ever - p) * adj)
            carry = adj * (keep * (1. - tl.load(Rho+t) - tl.load(Eta+t)))


class _PrefixScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, rho, eta, offsets):
        state = q.new_empty((len(q), 3))
        result = torch.empty_like(q)
        _prefix_fwd[(len(offsets)-1,)](q, rho, eta, offsets, state, result, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(q, rho, eta, offsets, state)
        return result

    @staticmethod
    def backward(ctx, grad):
        q, rho, eta, offsets, state = ctx.saved_tensors
        dr, de = torch.empty_like(rho), torch.empty_like(eta)
        _prefix_bwd[(len(offsets)-1,)](q, rho, eta, offsets, state, grad.contiguous(), dr, de,
                                      num_warps=1, enable_fp_fusion=False)
        return None, dr, de, None


class GoldHistory:
    """Cache only label-derived TRAIN metadata. Feature keys still use current parameters."""
    def __init__(self, records, device, dtype=torch.float32):
        data, self.lengths = [], []
        for record in records:
            ids = np.asarray(record['retained_original_step_ids'])
            y, c = map(np.asarray, (record['step_hallucination'], record['prefix_hallucination']))
            if (not len(ids) or ids.ndim != 1 or np.any(np.diff(ids) <= 0) or ids.shape != y.shape
                or c.shape != y.shape or not np.isin(y, (0,1)).all() or not np.isin(c, (0,1)).all() or np.any(y > c)):
                raise ValueError('Invalid retained TRAIN record')
            source, kind, age = -1, 0, 0
            row = np.empty((len(y), 5), dtype=np.int32)
            for t, (step, prefix) in enumerate(zip(y,c)):
                row[t] = (t-source if source >= 0 else -1, kind, age, step, prefix)
                new_kind = 1 if prefix else (-1 if kind != 0 else 0)
                age = age+1 if new_kind and kind == new_kind and not step else 0
                if step:
                    source = t
                kind = new_kind
            data.append(row)
            self.lengths.append(len(row))
        all_meta = np.concatenate(data)
        self.history = torch.as_tensor(all_meta[:, :3].copy(), device=device).split(self.lengths)
        self.labels = torch.as_tensor(all_meta[:, 3:].copy(), dtype=dtype, device=device).split(self.lengths)

    def batch(self, ids):
        return (tuple(self.lengths[i] for i in ids), torch.cat([self.history[i] for i in ids]),
                torch.cat([self.labels[i] for i in ids]))


def training_events(net, x, lengths, history, *, kernel=False):
    """Use cached temporal indices from this exact batch's earlier retained gold steps."""
    if not net.training or history.shape != (len(x),3) or not lengths or sum(lengths) != len(x):
        raise ValueError('Expected aligned retained TRAIN features and prior gold metadata')
    source_lag, kind, age = history.unbind(-1)
    q, raw_rho, raw_eta = [head(x).squeeze(1) for head in (net.step, net.recovery, net.reentry)]
    if net.use_age:
        effects = F.linear(log_age_basis(age.to(x)), torch.stack((net.age_rho, net.age_eta)))
    if net.use_content:
        k = F.normalize(net.projection((x-net.mu)/net.sigma), dim=-1, eps=1.e-8)
        index = torch.arange(len(x),device=x.device)
        old = k.index_select(0,(index-source_lag.clamp_min(0)).long())
        old = torch.where((source_lag >= 0)[:,None],old,0.)
        reads = F.linear(relation_features(k, old),torch.stack((net.relation_rho,net.relation_eta)))
        effects = effects + reads if net.use_age else reads
    if net.use_age or net.use_content:
        raw_rho = raw_rho + torch.where(kind==1,effects[:,0],0.)
        raw_eta = raw_eta + torch.where(kind==-1,effects[:,1],0.)
    q, rho, eta = q.sigmoid(), raw_rho.sigmoid(), raw_eta.sigmoid()
    if kernel:
        if triton is None or not x.is_cuda or x.dtype != torch.float32:
            raise RuntimeError('The fused TRAIN recurrence requires CUDA, Triton and FP32')
        offsets = torch.tensor([0,*accumulate(lengths)],device=x.device,dtype=torch.int32)
        p = _PrefixScan.apply(q.detach().contiguous(),rho.contiguous(),eta.contiguous(),offsets)
    else:
        p = _predicted_prefix(q,rho,eta,lengths)
    return torch.stack((q,p,rho,eta),1)


def gate(device='cpu', *, kernel=False):
    """Compare shuffled complete batches, all parameter gradients and one Adam update."""
    from copy import deepcopy
    from state_model import StateModel, marginal_bce

    rng=np.random.default_rng(23)
    lengths=[1,35,193,2,17,6,39]
    records=[]
    for n in lengths:
        y=(rng.random(n)<.16).astype(int)
        c=np.maximum(y,(rng.random(n)<.45).astype(int))
        records.append(dict(retained_original_step_ids=(2*np.arange(n)).tolist(),
                            step_hallucination=y.tolist(),prefix_hallucination=c.tolist()))
    ids=[4,2,3,0,1,6]
    dtype=torch.float32 if kernel else torch.float64
    history=GoldHistory(records,device,dtype)
    order,meta,y=history.batch(ids)
    with torch.random.fork_rng(devices=[] if device=='cpu' else [torch.cuda.current_device()]):
        torch.manual_seed(10)
        all_x=[torch.randn(n,57,device=device,dtype=dtype) for n in lengths]
        for arm in ('age','content','both'):
            model=StateModel(57,arm).to(device=device,dtype=dtype)
            for name,param in model.named_parameters():
                if name.startswith(('age_','relation_')):
                    with torch.no_grad():
                        param.normal_(std=.25)
            other=deepcopy(model)
            opts=[m.make_optimizer() for m in (model,other)]
            x=torch.cat([all_x[i] for i in ids]).requires_grad_()
            z=x.detach().clone().requires_grad_()
            base=model.training_batch_events(x,order,y)
            fast=training_events(other,z,order,meta,kernel=kernel)
            tol=dict(atol=2e-6,rtol=3e-5) if kernel else dict(atol=2e-12,rtol=2e-10)
            torch.testing.assert_close(fast,base,**tol)
            for pred in (base,fast):
                marginal_bce(pred[:,:2],y[:,0],y[:,1]).backward()
            torch.testing.assert_close(x.grad,z.grad,**tol)
            for a,b in zip(model.parameters(),other.parameters()):
                torch.testing.assert_close(a.grad,b.grad,**tol)
            for opt in opts:
                opt.step()
            for a,b in zip(model.parameters(),other.parameters()):
                torch.testing.assert_close(a,b,**tol)
    return {'device':device,'kernel':kernel,'three_ablation_outputs_gradients_and_Adam':True}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-gate',action='store_true')
    opt=parser.parse_args()
    print(gate('cuda' if opt.gpu_gate else 'cpu',kernel=opt.gpu_gate))
