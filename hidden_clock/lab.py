"""Tomography and independent remeasurement of chosen qubits as a pointer."""
import numpy as np
import torch as t
from engine import moments,permute,rotate
from source import P
def sample(x,m,rng):
    return 2*rng.binomial(m,np.clip((1+x)*.5,0,1))/m-1
def singles(w):
    a=moments(w).cpu().numpy()
    assert np.max(abs(a[...,3]-1))<1e-10
    return a[:,:,:3]
def read(w,ids,axis):
    N=len(axis)
    matter=np.setdiff1d(np.arange(N),ids)
    A=np.tile(np.eye(2,dtype=complex),(N,1,1))
    for i in ids:
        _,e=np.linalg.eigh(np.tensordot(axis[i],P,axes=1))
        A[i]=e[:,::-1].conj().T
    u=rotate(w,A,ids)
    y=permute(u,np.r_[matter,ids])
    b=len(y); T=1<<len(ids)
    # instrument returns probabilities and conditional spin observations
    z=moments(y.reshape(b*T,-1)).reshape(b,T,len(matter),4).cpu().numpy()
    mass=z[:,:,:,3]
    assert abs(mass.sum(1)-1).max()<1e-9
    return mass[:,:,0],z[:,:,:,:3]/np.maximum(mass[:,:,:,None],1e-30)
