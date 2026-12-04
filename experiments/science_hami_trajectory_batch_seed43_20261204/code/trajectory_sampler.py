"""One shuffled trajectory order; complete, contiguous position coverage."""
import torch

def epoch_positions(records,generator):
    lengths=[len(r['retained_original_step_ids']) for r in records]
    starts=[];cursor=0
    for n in lengths:
        starts.append(cursor);cursor+=n
    order=torch.randperm(len(lengths),generator=generator).tolist()
    return torch.cat([torch.arange(starts[i],starts[i]+lengths[i],dtype=torch.int64) for i in order])

def gate():
    records=[{'retained_original_step_ids':list(range(n))} for n in [9,301,2,700,45]]
    rng=torch.Generator().manual_seed(42);a=epoch_positions(records,rng)
    assert torch.equal(a.sort().values,torch.arange(1057))
    boundaries=[(0,9),(9,310),(310,312),(312,1012),(1012,1057)]
    for lo,hi in boundaries:
        where=torch.nonzero((a>=lo)&(a<hi)).flatten()
        assert torch.equal(where,torch.arange(int(where[0]),int(where[0])+hi-lo))
        assert torch.equal(a[where],torch.arange(lo,hi))
    state=rng.get_state();b=epoch_positions(records,rng);rng.set_state(state)
    assert torch.equal(b,epoch_positions(records,rng)) and not torch.equal(a,b)
    assert [len(x) for x in a.split(256)]==[256,256,256,256,33]
    return dict(status='PASS',complete_coverage=True,no_duplicate_positions=True,contiguous_within_trajectory=True,full_state_rng_resume=True)

if __name__=='__main__':
    import json
    print(json.dumps(gate()))
