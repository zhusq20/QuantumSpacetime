import numpy as np, torch as t
from source import create,chunks,P,reference
from lab import singles,read
from find import select
from functools import reduce

def test(rank):
    t.cuda.set_device(rank)
    z=create(14,3,52,8)
    y=next(chunks(z))
    N=14;n=11
    ids,ax,d,e=select(singles(y))
    assert np.array_equal(ids,np.flatnonzero(z['order']>=n)),(d,z['order'])
    assert np.min(abs((reference(z)[ids,:,2]*ax[ids]).sum(1)))>1-1e-10
    bits=np.arange(1<<n)
    signs=1-2*((bits[:,None]>>np.arange(n))&1)
    ph=np.exp(-1j*(.5*((signs@z['J'])*signs).sum(-1)+signs@z['h']))
    states=[reduce(np.kron,z['u'][0,::-1])]
    for _ in range(7):
        v=states[-1]*ph
        for i in range(n):
            v=np.cos(z['beta'])*v-1j*np.sin(z['beta'])*v[bits^(1<<i)]
        states.append(v)
    a=np.stack(states)[z['tau']].reshape([2]*N)/np.sqrt(8)
    a=a.transpose(N-1-z['order'][::-1])
    for i,m in enumerate(z['R']):
        a=np.moveaxis(np.tensordot(m,a,axes=(1,N-i-1)),0,N-i-1)
    err=abs(a.ravel()-y[0].cpu().numpy()).max()
    assert err<1e-12,err
    m,o=read(y,ids,ax)
    assert abs(m-1/8).max()<1e-10
    print('anonymous CPU/GPU amplitude, mass errors',err,abs(m-1/8).max(),flush=True)
if __name__=='__main__':test(0)
