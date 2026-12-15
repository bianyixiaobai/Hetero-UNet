"""Check bidirectional scan primitive against a sequential recurrence."""
import torch
from torch.nn import functional as F
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerMMFlare import inner
import sys
torch.manual_seed(1234)
torch.set_num_threads(2)
dev = sys.argv[1] if len(sys.argv)>1 else "cpu"
def make(*shape):
    return (torch.randn(*shape,device=dev)*.3).requires_grad_()
x,w,b,p,d,a,skip,bias = params = [make(*s) for s in [
    (2,16,137),(8,1,4),(8,),(7,8),(8,1),(8,3),(8,),(8,)]]
A=-a.exp()
got=inner(x,w,b,p,d,A,None,None,skip,bias,True)
u,z=x.chunk(2,1)
u=F.silu(F.conv1d(u,w,b,padding=3,groups=8)[:,:,:137]).transpose(1,2)
r,B,C=F.linear(u,p).split([1,3,3],2)
dt=F.softplus(F.linear(r,d,bias))
h=0
out=[]
for i in range(137):
    step=dt[:,i,:,None]
    h=(step*A).exp()*h+step*u[:,i,:,None]*B[:,i,None]
    out.append((h*C[:,i,None]).sum(-1)+skip*u[:,i])
ref=torch.stack(out,2)*F.silu(z)
torch.testing.assert_close(ref,got,atol=2e-5,rtol=2e-4)
g=torch.autograd.grad(got.sum(),params,retain_graph=True)
h=torch.autograd.grad(ref.sum(),params)
for m,n in zip(g,h):
    torch.testing.assert_close(m,n,atol=1e-4,rtol=1e-3)
print("scan max error",float((ref-got).detach().abs().max()),"gradient",max(float((m-n).abs().max()) for m,n in zip(g,h)))
