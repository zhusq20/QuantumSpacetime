"""Independent dense/split checks. No calibration parameters are chosen here."""
import json
from pathlib import Path
import numpy as np
import torch as t
from state import check,simulate,exact_cpu,input_state
from rotor import data

def autonomous():
    n=8
    D=256
    r=np.random.default_rng(8102)
    A=r.integers(-4,5,(n,n))
    A=np.triu(A,1); A=A+A.T
    bit=(np.arange(1<<n)[:,None]>>np.arange(n))&1
    E=((bit@A)*bit).sum(1)//2
    levels=np.arange(-D//2,D//2)
    labels=r.permutation(D)
    theta=2*np.pi*labels/D
    psi=r.normal(size=1<<n)+1j*r.normal(size=1<<n)
    psi/=np.linalg.norm(psi)
    # A joint, explicitly static energy-basis ket with H_C+H_S=0.
    state=np.zeros((D,len(psi)),complex)
    state[D//2-E,np.arange(len(psi))]=psi
    residual=np.linalg.norm((levels[:,None]+E[None,:])*state)
    bras=np.exp(1j*theta[:,None]*levels[None,:])/np.sqrt(D)
    conditioned=bras@state
    err=abs(conditioned*np.sqrt(D)-psi[None]*np.exp(-1j*theta[:,None]*E)).max()
    uniform=abs((abs(conditioned)**2).sum(1)-1/D).max()
    rho=conditioned.T@conditioned.conj()
    comm=np.linalg.norm((E[:,None]-E[None,:])*rho)
    # Check raw one-site signals by dense projection for a random probe.
    i=2
    bits=r.integers(0,2,n);bits[i]=0
    x=bits@(1<<np.arange(n))
    basis=[x,x+2**i]
    clock=np.zeros((D,2),complex)
    clock[D//2-E[basis],np.arange(2)]=1/np.sqrt(2)
    u=bras@clock*np.sqrt(D)
    v=2*u[:,0]*u[:,1].conj()
    pulse=abs(v-np.exp(1j*theta*(bits@A[:,i]))).max()
    return dict(PW_energy=residual,PW_full=err,uniform=uniform,reduced_stationarity=comm,phase=pulse)

def history_dense():
    # Compare a dense open-chain propagation constraint with the history
    # produced by sequential evolution. Random outcome permutation included.
    r=np.random.default_rng(39012)
    n=5; T=12; D=2**n
    U=np.array([[1.+0j]])
    angle=.28
    for _ in range(n):
        U=np.kron(U,[[np.cos(angle),-1j*np.sin(angle)],[-1j*np.sin(angle),np.cos(angle)]])
    U*=np.exp(1j*r.uniform(-1,1,D))[None,:]
    p=r.permutation(T)
    B=np.zeros(((T-1)*D,T*D),complex)
    psi=np.zeros((T,D),complex)
    psi[p[0]]=r.normal(size=D)+1j*r.normal(size=D)
    for k in range(T-1):
        sl=slice(D*k,D*(k+1))
        B[sl,D*p[k]:D*(p[k]+1)]=-U
        B[sl,D*p[k+1]:D*(p[k+1]+1)]=np.eye(D)
        psi[p[k+1]]=U@psi[p[k]]
    v=psi.ravel()/np.linalg.norm(psi)
    H=B.conj().T@B/2
    residual=np.linalg.norm(H@v)
    # A pointer-diagonal observable cannot distinguish the dephased state.
    rho=np.outer(v,v.conj()).reshape(T,D,T,D)
    dephased=rho*np.eye(T)[:,None,:,None]
    indist=max(np.linalg.norm(rho[i,:,i,:]-dephased[i,:,i,:]) for i in range(T))
    dep_energy=np.trace(H@dephased.reshape(T*D,T*D)).real
    assert abs(dep_energy-(T-1)/T)<1.e-12
    return dict(history_stationary=residual,pointer_dephased_error=indist),dep_energy

def full_check():
    # Use all 2^32 amplitudes of a factorizable history. Compare a random subset
    # and all one-spin observations to 3 independent CPU simulations.
    r=np.random.default_rng(250331)
    S=r.choice([-1.,1.],(1,27));J=np.zeros((27,27));h=r.uniform(-.02,.02,27)
    beta=.355
    blocks=[]
    for i in range(3):
        a=r.uniform(-.14,.14,(9,9));a=np.triu(a,1);a+=a.T.copy()
        J[i::3,i::3]=a
        u=np.array([1.+0j])
        for z in S[0,i::3]/np.sqrt(2):
            u=np.kron([np.sqrt((1+z)/2),1j*np.sqrt((1-z)/2)],u)
        blocks.append(exact_cpu(u,a,h[i::3],beta,32))
    sig,w=simulate(input_state(S),J,h,beta,32,True,True)
    sig=sig.cpu().numpy()[:,0]
    ix=r.integers(0,1<<32,size=1000000)
    obs=w.reshape(-1)[t.as_tensor(ix,device='cuda')].cpu().numpy()
    expected=np.ones(len(ix),complex)
    maxerr=0
    for i,block in enumerate(blocks):
        ids=sum(((ix>>(3*j+i))&1)<<j for j in range(9))
        expected*=block[ix>>27,ids]
        for j in range(9):
            v=block.reshape(32,-1,2,1<<j)
            x,y=v[:,:,0],v[:,:,1]
            c=2*(x.conj()*y).sum((1,2))
            z=(abs(x)**2-abs(y)**2).sum((1,2))
            maxerr=max(maxerr,np.max(abs(sig[:,3*j+i,:3]-np.stack([c.real,c.imag,z],1))))
    return dict(large_relative_amplitude=np.linalg.norm(expected-obs)/np.linalg.norm(expected),large_signal=maxerr)
if __name__=='__main__':
    check(0)
    metrics,energy=history_dense()
    metrics.update(autonomous());metrics.update(full_check())
    assert max(metrics.values())<1e-10
    metrics['dephased_energy']=energy
    print(metrics)
    Path('results/verification.json').write_text(json.dumps(metrics,indent=2))
