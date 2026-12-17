import numpy as np
import torch as T
from spin import graphs, readout, product, evolve, DT, ANGLE
rng=np.random.default_rng(612174)
J=graphs(16,[0,1],rng)
S=rng.choice([-1.,1.],(2,64,16))
h=rng.uniform(-.12,.12,(2,16))
p=product(S[:,0]/np.sqrt(2),np.pi/2)
out=evolve(p,J,1,0.,fields=h).cpu().numpy()
got=np.empty((2,16),complex)
for i in range(16):
    v=out.reshape(2,-1,2,1<<i)
    got[:,i]=-2j*(v[:,:,0].conj()*v[:,:,1]).sum((1,2))
expected=readout(J,S[:,:1])[:,0]*np.exp(2j*DT*h)
err=np.max(abs(got-expected))
print('Local-field 16-spin signal error',err)
assert err<1.e-12
