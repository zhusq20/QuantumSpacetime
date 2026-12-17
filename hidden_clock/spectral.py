"""Independent ideal tomography variant. The rank test and order use only clock marginals."""
import numpy as np
from pathlib import Path
import time,sys
import torch as t
from lab import read
from source import chunks
from find import select,estimate

def recover(rho):
    # The real span of centered Hermitian matrices is the off-diagonal
    # Toeplitz space in the unknown frame. Build a Hilbert-Schmidt basis.
    T=rho.shape[1]
    a=(rho-rho.mean(0)).reshape(len(rho),-1)*T
    _,s,V=np.linalg.svd(np.c_[a.real,a.imag],full_matrices=False)
    assert s[2*T-3]>1e-9
    H=(V[:2*T-2,:T*T]+1j*V[:2*T-2,T*T:]).reshape(-1,T,T)
    H=(H+H.conj().transpose(0,2,1))*.5
    gram=np.sum(H@H,axis=0)
    val,Y=np.linalg.eigh(gram)
    ends=Y[:,-2:]
    block=ends.conj().T@H@ends
    # End-to-end Hermitian blocks span two Pauli axes. Their common
    # perpendicular singles out both endpoint projectors in that plane.
    z=block[:,0,1]
    Q=np.stack([z.real,-z.imag,(block[:,0,0]-block[:,1,1]).real/2],1)
    x,y,z=np.linalg.svd(Q,full_matrices=False)[2][-1]
    e=ends@np.linalg.eigh(np.array([[z,x-1j*y],[x+1j*y,-z]]))[1][:,0]
    rows=H@e
    # Squared coupling to one endpoint rises as 1/(T-d), d=1..T-1.
    d,W=np.linalg.eigh(rows.T@rows.conj())
    err=abs(d-np.r_[0.,1./np.arange(T-1,0,-1)]).max()
    # Each recovered vector must be a product state of the same local axes.
    ids=[]
    axis=[]
    for j in range(T.bit_length()-1):
        u=np.moveaxis(W.reshape(*([2]*(T.bit_length()-1)),T),-2-j,0).reshape(2,-1,T)
        b=u[:,:,0]@u[:,:,0].conj().T
        axis.append([2*b[0,1].real,-2*b[0,1].imag,(b[0,0]-b[1,1]).real])
        prob=np.einsum('iqt,ij,jqt->t',u.conj(),b,u).real
        ids.append((prob<.5).astype(int)<<j)
        err=max(err,np.minimum(abs(prob-1),abs(prob)).max())
    r=np.sum(ids,axis=0)
    assert len(np.unique(r))==T and err<1e-6,(r,err)
    return r,np.asarray(axis),err

def compute(name):
    with np.load('results/blind/'+name) as d:
        ids,ax,_,_=select(d['exact'])
    with np.load('results/joint/'+name) as d:
        r,ax[ids],err=recover(d['rho'])
    # Simulator returns remeasurements at the chosen, unlabeled axes only.
    with np.load('results/sealed/'+name) as d:z=dict(d)
    obs=np.concatenate([read(w,ids,ax)[1] for w in chunks(z)])
    purity=(obs**2).sum(-1).mean((0,2))
    if purity[r[0]]<purity[r[-1]]:r=r[::-1]
    beta,F,J,h=estimate(obs,r)
    return dict(ids=ids,axes=ax,r=r,beta=beta,F=F,J=J,h=h,err=err)
def main(rank):
    t.cuda.set_device(rank)
    root=Path('results/spectral')
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    for p in sorted(Path('results/joint').glob('*.npz'))[rank::8]:
        x=compute(p.name)
        np.savez_compressed(root/p.name,**x)
        print(p.name,x['err'],time.monotonic()-start,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
