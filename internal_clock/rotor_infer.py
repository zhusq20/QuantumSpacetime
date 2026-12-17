"""Fit a common periodic phase from unordered conditional spin measurements.
Inputs contain no clock labels, clock dimension, physical times or couplings.
"""
import numpy as np
import torch as t
M=56 # allowed integer frequencies, not a list of actual transition energies
def phase(a):
    return t.atan2(a.imag,a.real)
def unit(a):
    return t.polar(t.ones_like(a),a)
def dot(z,theta):
    # z: B,R,K. Candidate phase trajectories: B,P,K.
    # score each trial harmonic for each response.
    b,p,k=theta.shape
    hs=t.arange(-M,M+1,dtype=t.float64,device=z.device)
    base=unit(theta[:,:,None,:]*hs[None,None,:,None]).flatten(1,2)
    s=(base @ z.mH).real/k
    return s.view(b,p,len(hs),z.shape[1])

def synchronize(z):
    # Candidate phases from pairwise frequency differences. Adjacent
    # harmonics can produce the fundamental even without an isolated unit edge.
    b,r,k=z.shape
    w=unit(phase(z))
    size=min(128,r//2)
    ids=t.linspace(0,r-1,2*size,device=z.device).round().long()
    cand=phase(w[:,ids[::2]]*w[:,ids[1::2]].conj())
    sub=t.linspace(0,r-1,min(96,r),device=z.device).round().long()
    scores=dot(w[:,sub],cand).amax(2).mean(2)
    a=cand[t.arange(b,device=z.device),scores.argmax(1)]
    for _ in range(5):
        f=dot(w,a[:,None])[:,0].argmax(1)-M
        rel=phase(w*unit(-f[:,:,None]*a[:,None]))
        a=a+(rel*f[:,:,None]).sum(1)/f.square().sum(1,keepdim=True).clamp_min(1)
    return phase(unit(a)),f.double()

def infer(z,S):
    # S: known occupation patterns of the other spins; J diagonal fixed to zero.
    b,k,r,n=z.shape
    a,f=synchronize(z.permute(0,2,3,1).reshape(b,r*n,k))
    F=f.reshape(b,r,n)
    G=t.linalg.pinv(S)@F
    J=t.round(.5*(G+G.mT))
    J.diagonal(dim1=-2,dim2=-1).zero_()
    return a,J

def predict_new(z,S,J):
    # New anonymous clock outcomes and new preparations. Infer time counting
    # only the data in the new probes, never the held-out state's amplitudes.
    b,k,r,n=z.shape
    f=(S@J).reshape(b,r*n)
    w=unit(phase(z.reshape(b,k,-1)))
    grid=t.arange(512,device=z.device,dtype=t.float64)*(2*np.pi/512)
    likelihood=(w@unit(grid[None,:,None]*f[:,None,:]).mH).real
    a=grid[likelihood.argmax(-1)]
    for _ in range(4):
        delta=phase(w*unit(-f[:,None]*a[:,:,None]))
        a+=((delta*f[:,None]).sum(-1)/f.square().sum(-1,keepdim=True).clamp_min(1))
    return phase(unit(a))
