"""Independent numerical checks on stored results and the CUDA simulator."""
from pathlib import Path
import numpy as np
import json
import sys

import torch as T
from spin import evolve, graphs, product, ANGLE, DT, STEPS

def volume(n,d,r):
    steps=[1,2,d-2,d-1,d,d+1,d+2]
    seen={0}; frontier={0}
    for _ in range(r):
        frontier={(i+s*j)%n for i in frontier for j in steps for s in [-1,1]}-seen
        seen.update(frontier)
    return len(seen)

def geometry():
    N=2**20
    for r in (1,2,4,8,16,32,64,128):
        assert volume(N,1024,r)==(4*r+1)*(2*r+1)
        assert 4*r+1<=volume(N,8,r)<=20*r+1
    for idx in [0,1047550,2**20-1,391624]:
        with np.load(f'results/pockets/{idx//4096:03d}.npz') as d:
            i=idx%4096
            a=d['low'][i]
            b=d['high'][i]
            k=2*np.pi*np.arange(N)/N
            u,v=np.cos((np.array([a,b])+.5)*(2*np.pi/N))
            g=(np.cos(k)-u)*(np.cos(k)-v)
            for m,key in [(8,'W8'),(1024,'WL')]:
                e=g*(1+.6*np.cos(m*k))
                occ=e<0
                p=abs(np.fft.ifft(np.exp(-64j*e)*occ))**2/occ.mean()
                assert np.array_equal(1+np.searchsorted(np.cumsum(np.sort(p)[::-1]),[.5,.75,.9]),d[key][i])
    print('BFS and independent full-size hole checks passed.')

def large_vector():
    # The 30-spin CUDA path with 3 independent, interleaved 10-site systems.
    # Validate by exact factorization, without re-using CUDA evolution rules.
    from spin import exact_cpu
    rng=np.random.default_rng(711)
    n=30
    J=np.zeros((n,n))
    z=rng.uniform(-1,1,(1,n))
    phi=rng.uniform(0,2*np.pi,(1,n))
    blocks=[]
    for j in range(3):
        a=rng.uniform(-.65,.65,(10,10))
        a=np.triu(a,1)
        a=a+a.T
        J[j::3,j::3]=a
        v=np.array([1.+0j])
        for t,w in zip(z[0,j::3],phi[0,j::3]):
            v=np.kron([np.sqrt(.5*(1+t)),np.exp(1j*w)*np.sqrt(.5*(1-t))],v)
        blocks.append(exact_cpu(v,a,STEPS,ANGLE))
    psi=product(z,phi)
    actual=evolve(psi,J[None],STEPS)
    ix=rng.integers(0,2**30,size=1000000)
    expected=np.ones(len(ix),complex)
    for j,block in enumerate(blocks):
        keys=sum(((ix>>(3*k+j))&1)<<k for k in range(10))
        expected*=block[keys]
    obs=actual[0,T.as_tensor(ix,device='cuda')].cpu().numpy()
    error=np.linalg.norm(obs-expected)/np.linalg.norm(expected)
    assert error<1e-12
    print('Independent 30-spin check, relative L2 on one million amplitudes:',error)

if __name__=='__main__':
    geometry()
    large_vector()
