import numpy as np,torch
class PackedBatch:
    def __init__(self):
        self.buffer=None
    def __call__(self,model,rows,indices):
        chosen=[rows[i] for i in indices]
        n=sum(len(row) for row,_ in chosen)
        if self.buffer is None or self.buffer.shape[0]<n:
            self.buffer=None
            self.buffer=torch.empty((n,chosen[0][0].shape[1]),dtype=torch.int16,pin_memory=True)
        view=self.buffer[:n]
        out=view.numpy().view(np.uint16)
        offset=0
        for row,_ in chosen:
            out[offset:offset+len(row)]=row
            offset+=len(row)
        tokens=view.to(model.step.weight.device,non_blocking=False).view(torch.bfloat16)
        sizes=[n for _,lengths in chosen for n in lengths]
        trajectories=[len(lengths) for _,lengths in chosen]
        from state_model import _NativeFilter
        return _NativeFilter.apply(model.logits(tokens,sizes,tuple(trajectories)),tuple(trajectories))


def gate():
    # Exercise non-contiguous slices, both trajectory boundaries, and buffer reuse.
    from pool_v4 import Detector,scores
    rng=np.random.default_rng(41)
    bank=rng.integers(0,65536,(45,32),dtype=np.uint16)
    bank=(bank%3450+12500).astype(np.uint16)
    rows=[(bank[3:10],[2,5]),(bank[15:26],[3,5,3]),(bank[29:33],[4])]
    packed=PackedBatch()
    model=Detector(32).cuda().eval()
    with torch.no_grad():
        for ids in ([1,0],[2],[0,2,1]):
            want=np.concatenate([rows[i][0] for i in ids])
            a=packed(model,rows,ids)
            assert np.array_equal(packed.buffer[:len(want)].numpy().view(np.uint16),want)
            torch.testing.assert_close(a,scores(model,rows,ids),rtol=0,atol=0)
    print('Pinned BF16 batches and event outputs are bit-identical',flush=True)



    import copy
    a=Detector(32).cuda().train()
    b=copy.deepcopy(a)
    state=torch.cuda.get_rng_state()
    pred=scores(a,rows,[2,0,1])
    pred.sum().backward()
    torch.cuda.set_rng_state(state)
    other=packed(b,rows,[2,0,1])
    other.sum().backward()
    torch.testing.assert_close(pred,other,rtol=0,atol=0)
    for p,q in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    print('Gradients equal')
