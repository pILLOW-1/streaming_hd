"""Science staging with bounded parallel direct reads and a partial, immutable device cache."""
import os,sys,time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import fast_inputs as f
import torch,numpy as np
from pool_v4 import corrected
from pool_v4 import scores,Detector
from collections import deque
from concurrent.futures import ThreadPoolExecutor

def prefetch(rows,src):
    rows=iter(rows)
    with ThreadPoolExecutor(18) as pool:
        jobs=deque()
        total=0
        for row in rows:
            size=src[row['sample_id']][4]*10240
            while jobs and (total+size>4000*2**20 or len(jobs)>=24):
                old,n,j=jobs.popleft()
                yield old,j.result()
                total-=n
            jobs.append((row,size,pool.submit(f.source.read_row,row,src)))
            total+=size
        for old,n,j in jobs:yield old,j.result()

class Cache:
    def __init__(self,bank,limit=None):
        self.bank=bank
        self.host=torch.from_numpy(bank.view(np.int16))
        self.pin=False
        if not isinstance(bank,np.memmap):
            try:
                self.pin=torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(),bank.nbytes,0)==0
            except Exception:pass
        available=torch.cuda.mem_get_info()[0]
        if limit is None:limit=max(0,(available-14*2**30)//(bank.shape[1]*2))
        n=min(len(bank),limit)
        self.gpu=self.host[:n].cuda()
        print('DEVICE_CACHE',n,'PIN',self.pin,flush=True)
    def __call__(self,model,rows,indices):
        chosen=[rows[i] for i in indices]
        out=torch.empty((sum(len(x) for x,_ in chosen),self.bank.shape[1]),device='cuda',dtype=torch.int16)
        cursor=0
        for x,_ in chosen:
            begin=(x.ctypes.data-self.bank.ctypes.data)//self.bank.strides[0]
            end=begin+len(x)
            assert 0<=begin<end<=len(self.bank)
            src=self.gpu if end<=len(self.gpu) else self.host
            out[cursor:cursor+len(x)].copy_(src[begin:end],non_blocking=True)
            cursor+=len(x)
        lens=[n for _,ls in chosen for n in ls]
        splits=tuple(len(ls) for _,ls in chosen)
        z=model.logits(out.view(torch.bfloat16),lens,splits)
        return z if model.training else corrected(z,splits)
    def close(self):
        torch.cuda.synchronize()
        if self.pin:torch.cuda.cudart().cudaHostUnregister(self.host.data_ptr())

if __name__=='__main__':
    if sys.argv[1]=='gate':
        bank=np.random.default_rng(8).integers(13000,15500,(57,32),dtype=np.uint16)
        rows=[(bank[2:15],[1,12]),(bank[18:40],[4,3,15]),(bank[44:51],[7])]
        cache=Cache(bank,17)
        net=Detector(32).cuda()
        for ids in [[2,0,1],[0,1],[0]]:
            v=scores(net,rows,ids)
            w=cache(net,rows,ids)
            torch.testing.assert_close(v,w,rtol=0,atol=0)
            for a,b in zip(*(torch.autograd.grad(x.sum(),tuple(net.parameters())) for x in (v,w))):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
        cache.close()
        print("PASS cache order, outputs and gradients")
    else:
        domain=sys.argv[2]
        layer,prev=map(int,sys.argv[3:5])
        if domain!='Science':
            f.trainer.fit(domain,layer)
            sys.exit()
        try:fd=os.pidfd_open(prev) if prev else None
        except ProcessLookupError:fd=None
        f.source.prefetched=prefetch
        def inputs(domain,layer,parts):
            x=f.ScienceInputs(domain,layer,parts,fd)
            f.trainer.scores=Cache(x.bank)
            return x
        f.trainer.Inputs=inputs
        try:f.trainer.fit(domain,layer)
        finally:
            if fd is not None:os.close(fd)
            if isinstance(f.trainer.scores,Cache):f.trainer.scores.close()
