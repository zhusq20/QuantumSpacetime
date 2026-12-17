"""No simulator, system-size list or scoring labels. The only inputs are state arrays."""
import torch as t
import numpy as np
from discover import factor,Rejected
from ops import reduce_one,order_rows,reduced

def clock_svd(rho,tail=False):
    T=len(rho[0]);a=(rho-rho.mean(0)).reshape(len(rho),-1)*T
    _,s,V=np.linalg.svd(np.c_[a.real,a.imag],full_matrices=False)
    k=2*T-2
    if len(s)<=k:raise Rejected('few preparations')
    gap=s[k]/max(s[k-1],1.e-15)
    if tail:gap=np.linalg.norm(s[k:])/max(np.linalg.norm(s),1e-15)
    H=(V[:k,:T*T]+1j*V[:k,T*T:]).reshape(-1,T,T)
    H=(H+H.conj().transpose(0,2,1))*.5
    # Toeplitz subspace determines endpoint pair, then either endpoint.
    ends=np.linalg.eigh(np.sum(H@H,axis=0))[1][:,-2:]
    block=ends.conj().T@H@ends
    z=block[:,0,1]
    Q=np.stack([z.real,-z.imag,(block[:,0,0]-block[:,1,1]).real/2],1)
    x,y,z=np.linalg.svd(Q,full_matrices=True)[2][-1]
    e=ends@np.linalg.eigh(np.array([[z,x-1j*y],[x+1j*y,-z]]))[1][:,0]
    rows=H@e
    d,W=np.linalg.eigh(rows.T@rows.conj())
    residual=abs(d-np.r_[0.,1./np.arange(T-1,0,-1)]).max()
    return gap,residual,W

def streams(psi,frame,C):
    D=len(psi);T=len(C)
    return ((C.mH@((frame.mH@psi).reshape(T,-1))).reshape(T,D//T,-1))*np.sqrt(T)

def step(a):
    # Each successive cross covariance has an unknown overall phase.
    blocks=a[1:]@a[:-1].mH
    align=t.sgn((blocks[0]*blocks.conj()).sum((1,2)))
    x=(blocks*align[:,None,None]).sum(0)
    L,s,R=t.linalg.svd(x)
    U=L@R
    # Strip global phase, then diagonalize a Hermitian function of U.
    U=U*t.sgn(t.trace(U)).conj()
    V=U*(1+.318j)
    _,P=t.linalg.eigh((V+V.mH)*.5)
    w=-t.angle((P.conj()*(U@P)).sum(0))
    H=(P*(w-w.mean()))@P.mH
    return U,H
def graph(H,ds):
    if len(ds)==1:return np.zeros((1,1))
    diag=[reduced(H,ds,[i]) for i in range(len(ds))]
    eye=[t.eye(d,dtype=H.dtype,device=H.device) for d in ds]
    idx=np.triu_indices(len(ds),1)
    parts=[]
    for i,j in zip(*idx):
        pair=reduced(H,ds,[i,j])
        # H is traceless, subtract its two one-site components.
        K=pair-t.kron(diag[i].contiguous(),eye[j])-t.kron(eye[i],diag[j].contiguous())
        parts.append(t.linalg.norm(K)/np.sqrt(ds[i]*ds[j]))
    weights=np.zeros((len(ds),len(ds)))
    weights[idx]=t.stack(parts).cpu().numpy()
    weights+=weights.T.copy()
    return weights

def infer(first,second,states,reverse=False):
    return from_frame(*factor(first,second),states,reverse=reverse)

def from_frame(ds,F,states,reverse=False,tail=False):
    y=F.mH@states
    if max(2*d-2 for d in ds)>=y.shape[1]: raise Rejected("insufficient preparations for full rank test")
    candidates=[clock_svd(reduce_one(y,ds,i).cpu().numpy(),tail) for i in range(len(ds))]
    gaps=np.array([a[0] for a in candidates])
    c=int(gaps.argmin())
    gap,residual,W=candidates[c]
    if not tail and (gap>.20 or residual>.10):raise Rejected('no common clock')
    order=[c]+[i for i in range(len(ds)) if i!=c]
    ix=order_rows(ds,order)
    frame=F[:,ix]
    sizes=[ds[i] for i in order]
    C=t.as_tensor(W.copy(),device=F.device)
    if reverse:C=C.flip(1)
    a=streams(states,frame,C)
    U,H=step(a)
    weights=graph(H,sizes[1:])
    edges=weights>.25*weights.max()
    return dict(dims=sizes,frame=frame,basis=C,weights=weights,edges=edges,U=U,H=H,
                gap=gap,other=np.sort(gaps)[1],residual=residual)
