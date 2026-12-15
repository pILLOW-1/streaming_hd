import numpy as np
import torch
def pools(visible, spans, origin, methods):
    out=np.empty((len(spans),visible.shape[1]*2),np.float32)
    acc=np.zeros(visible.shape[1],np.float64)
    den=0.
    previous=origin
    for i,(a,b) in enumerate(spans):
        assert previous<=a<b<=origin+len(visible)
        previous=b
        bag=visible[a-origin:b-origin]
        w=torch.exp(3*torch.linspace(0,1,len(bag),dtype=torch.float32))
        out[i,:len(acc)]=(torch.from_numpy(bag)*(w/w.sum())[:,None]).sum(0).numpy()
        decay=np.exp(-.003*len(bag))
        v=np.exp(.003*(np.arange(len(bag),dtype=np.float64)+1-len(bag)))
        acc=decay*acc+np.einsum('i,ij->j',v,bag,dtype=np.float64)
        den=decay*den+v.sum()
        out[i,len(acc):]=acc/den
    return out
def check_prefix():
    x=np.eye(7,dtype=np.float32)
    x[[0,2,3,6]]=np.nan
    z=pools(x,[(11,12),(14,16)],10,None)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z[0,7:],x[1])
    np.testing.assert_allclose(z[1,:7],np.average(x[4:6],axis=0,weights=np.exp([0.,3.])),rtol=1e-6)
    np.testing.assert_allclose(z[1,7:],np.average(x[[1,4,5]],axis=0,weights=np.exp(.003*np.arange(3))),rtol=1e-6)
