"""Embedded bit intervention and reversible detector, with a public, symmetric calibration."""
import numpy as np
import torch as t
from upstream.prepare import C

def examples(ds,s,count,g):
    # Independently randomized backgrounds. The source has an orthogonal 0/1 pair.
    def rand(shape):
        x=g.standard_normal(shape)+1j*g.standard_normal(shape)
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    z=np.ones((count,2,1),complex)
    for k,d in enumerate(ds):
        if k==s:
            a=rand((count,2,d))
            v=a[:,0];w=a[:,1]
            w-=(v.conj()*w).sum(1,keepdims=True)*v
            w/=np.linalg.norm(w,axis=-1,keepdims=True)
        else:a=rand((count,1,d))
        z=(z[:,:,:,None]*a[:,:,None,:]).reshape(count,2,-1)
    return z

def contrasts(Y,ds,r):
    # f, preparation, input bit, amplitude
    y=Y.reshape(*Y.shape[:3],*ds).movedim(3+r,3).reshape(*Y.shape[:3],ds[r],-1)
    rho=y@y.mH
    return rho[:,:,0]-rho[:,:,1]

def calibration(K):
    # Traceless contraction with equal and opposite contrast. Only the two
    # predicted channels enter here, never the interface actually used.
    a,b=K[0]+K[1],K[0]-K[1]
    scalar=lambda x,y:(x.conj()*y).sum((-2,-1),keepdim=True).real
    X=b-a*(scalar(a,b)/scalar(a,a).clamp(min=1e-25))
    X=X/t.linalg.eigvalsh(X).abs().amax(-1)[:,None,None].clamp(min=1e-12)
    advantage=scalar(K[0],X).flatten()/4
    return X,advantage
def act(matrix,z,ds,r):
    # matrix acts at site r of each wavefunction in a row array.
    a=z.reshape(*z.shape[:-1],*ds).movedim(r-len(ds),-1)
    b=(a.reshape(-1,ds[r])@matrix.T).reshape(a.shape)
    return b.movedim(-1,r-len(ds)).reshape(z.shape)

def record(z,ds,r,Z):
    # Coherent isometry on the last tick. Store response y and orthogonal mask k.
    # Branch order is x,k,y. The event flag (completed or not) is implicit.
    v,Q=t.linalg.eigh(Z)
    v=v.clamp(-1,1)
    K0=(Q*((1+v)/2).sqrt())@Q.mH
    K1=(Q*((1-v)/2).sqrt())@Q.mH
    xi=t.tensor([0,1,1,0],device=z.device)
    mask=t.tensor([0,1,0,1],device=z.device)
    sel=z[...,xi,:]*.5
    lo=act(K0,sel,ds,r);hi=act(K1,sel,ds,r)
    a=t.stack([lo,hi],dim=-2)
    flag=mask.bool()[:,None,None]
    a=t.where(flag,a.flip(-2),a)
    return a.reshape(*z.shape[:-2],2,2,2,z.shape[-1])
def prob(a):
    # x,y measured, k and matter ignored.
    return a.abs().square().sum((-3,-1))
def P_same(p):
    return p[...,0,0]+p[...,1,1]

def measure(world,s,r,g,draws=8,tests=64):
    U=world['powers'];F=world['F'];L=world['change']
    T,*ds=world['dims'];m=U.shape[-1]
    dev=U.device
    a=t.as_tensor(examples(ds,s,draws+tests,g),device=dev)
    y=(U[:,-1]@a[:draws].flatten(0,1).T).transpose(1,2).reshape(2,draws,2,m)
    K=contrasts(y,ds,r)
    vars,adv=calibration(K)
    k=int(t.argmax(adv));Z=vars[k]
    expected=t.stack([.5+adv[k],.5-adv[k]])
    # A fresh set of product backgrounds, independent dichotomic projectors
    # and independently chosen response times for the held-out prediction test.
    trial=t.as_tensor(g.integers(1,T,size=tests),device=dev)
    ytest=(U[:,trial]@a[draws:].transpose(-2,-1)).transpose(-2,-1)
    Ktest=contrasts(ytest,ds,r)
    vec=g.normal(size=(tests,ds[r]))+1j*g.normal(size=(tests,ds[r]))
    vec=t.as_tensor(vec/np.linalg.norm(vec,axis=1)[:,None],device=dev)
    ptest=.5+.5*t.einsum('ni,fnij,nj->fn',vec.conj(),Ktest,vec).real
    # Unread histories of the two input states. The same device must be
    # represented in the other frame by conjugating its operator.
    phi=(U@a[k].T).reshape(2,T*m,2)/np.sqrt(T)
    raw=F@phi
    # Coherently couple a persistent record at the completion flag. A real
    # intervention in A and a corresponding one local in B are different gates.
    zx=phi.reshape(2,T,m,2)[:,-1].transpose(-2,-1)*np.sqrt(T)
    out=record(zx,ds,r,Z)
    p=prob(out)
    # Use B's state, but implement A's physical recorder with its actual matrix
    # in B's frame. Check all eight coherent output branches after changing back.
    zb=(L.mH@phi[1]).reshape(T,m,2)[-1].T*np.sqrt(T)
    co=record(zb,ds,r,Z)
    block=L[:,-m:]@co.reshape(-1,m).T
    lifted=F[1]@block
    canonical=F[0][:,-m:]@out[0].reshape(-1,m).T
    pv=prob(lifted.T.reshape(2,2,2,-1))
    # Response port reduced to its marginal contains no information about frame.
    return dict(s=s,r=r,delta=adv[k],delta0=adv[0],index=k,signalP=ptest,
       joint=p,port_err=(P_same(p)-expected).abs().max(),
       marginal_err=(p.sum(-2)-.5).abs().max(),
       covariant_err=t.linalg.norm(lifted-canonical),
       covariant_TV=.5*(pv-p[0]).abs().sum(),
       passive=t.linalg.norm(raw[0]-raw[1]),basis=Z,source=a[k])
