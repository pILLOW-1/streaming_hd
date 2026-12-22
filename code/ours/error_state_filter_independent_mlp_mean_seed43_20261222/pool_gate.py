from pool_v4 import Detector,torch,nn
net=Detector(7)
x=torch.randn(9,7)
z=net.logits(x,[1,3,5],(2,1))
for i,head in enumerate(net.heads):
    sl=slice(i*512,(i+1)*512)
    ref=head(torch.stack([nn.functional.gelu(nn.functional.linear(v,net.proj.weight[sl],net.proj.bias[sl])).mean(0) for v in x.split([1,3,5])]))
    torch.testing.assert_close(z[:,i:i+1],ref)
    g=torch.autograd.grad(z[:,i].sum(),net.proj.weight,retain_graph=True)[0]
    assert [bool(a.abs().sum()) for a in g.chunk(3)]==[j==i for j in range(3)]
print("Independent heads PASS")
