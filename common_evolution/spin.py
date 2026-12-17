"""Blind interaction-graph reconstruction, with held-out full wave functions.
No graph labels, edge counts or true couplings are passed into fit().
"""
import ctypes, sys, time, json
from pathlib import Path
import numpy as np
import torch as T

ROOT=Path(__file__).resolve().parent
DT=.18
ANGLE=.31
STEPS=16
SHOTS=(1000,10000,100000)
M=(1,4,8,12,16,24,32,48,64)
CASES=['8','16','32','64','repeat4','low_shots','shuffle']
lib=ctypes.CDLL(str(ROOT/'kicks.so'))
lib.propagate.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_double]

def graphs(n,labels,rng):
    """Degree 4 in both classes, with randomized signed weights and site order."""
    b=len(labels)
    rows={16:4,25:5,30:5}[n]
    cols=n//rows
    J=np.zeros((b,n,n))
    site=np.arange(n)
    for i,kind in enumerate(labels):
        perm=rng.permutation(n)
        if kind==0:
            neighbors=[(site+1)%n,(site+2)%n]
        else:
            neighbors=[(site+cols)%n,site//cols*cols+(site+1)%cols]
        for dest in neighbors:
            J[i,perm,perm[dest]]=rng.choice([-1,1],n)*rng.uniform(.35,.85,n)
    J=J+J.transpose(0,2,1)
    assert ((J!=0).sum(2)==4).all()
    return J

def readout(J,S):
    # y=1/sqrt(2), z=s/sqrt(2). Measure Y and X in the frame before the
    # known final X rotation. The complex number is <Y>-i<X>.
    c=np.cos(2*DT*J)
    q=np.sin(2*DT*J)/np.sqrt(2.)
    return np.prod(c[:,None]+1j*S[:,:,None,:]*q[:,None],axis=-1)/np.sqrt(2.)

def sample(v,shots,rng):
    # Independent single-site, single-quadrature batches of preparations.
    def spin(a):
        return (2./shots)*rng.binomial(shots,(1+a)/2)-1
    return spin(v.real)+1j*spin(v.imag)

def fit(S,v):
    # Least squares, then symmetrize and threshold. Only the permissible
    # coupling range is known. No number of neighbors is fed to this estimator.
    B=np.linalg.pinv(S,rcond=1.e-10)@np.angle(v)
    B=.5*(B+B.transpose(0,2,1))
    n=B.shape[-1]
    B[:,np.arange(n),np.arange(n)]=0.
    J=np.arctan(np.tan(np.clip(B,-.24,.24))*np.sqrt(2))/(2*DT)
    J[np.abs(J)<.175]=0.
    return J

def metrics(J,est):
    p,q=J!=0,est!=0
    right=(p&q).sum((1,2))
    f=2*right/(p.sum((1,2))+q.sum((1,2)))
    exact=(p==q).all((1,2))
    err=np.linalg.norm(est-J,axis=(1,2))/np.linalg.norm(J,axis=(1,2))
    return np.stack([f,exact,err],axis=-1)

def evolve(psi,J,steps=STEPS,angle=ANGLE,fields=None):
    b,n,_=J.shape
    assert psi.shape==(b,1<<n) and psi.dtype==T.complex128 and psi.is_cuda
    idx,r,c=np.nonzero(np.triu(J,1))
    counts=np.bincount(idx,minlength=b)
    edge_slots=max(1,int(counts.max()))
    slots=np.arange(len(idx))-np.repeat(counts.cumsum()-counts,counts)
    bits=np.zeros((b,edge_slots),dtype=np.int32)
    strength=np.zeros((b,edge_slots))
    bits[idx,slots]=(1<<r)|(1<<c)
    strength[idx,slots]=J[idx,r,c]*DT
    if fields is not None:
        bits=np.hstack([bits,np.broadcast_to((1<<np.arange(n,dtype=np.int32)),(b,n))])
        strength=np.hstack([strength,DT*fields])
        edge_slots+=n
    masks=T.as_tensor(bits,device=psi.device)
    weights=T.as_tensor(strength,device=psi.device)
    v=psi.contiguous().clone()
    phase=T.empty_like(v)
    assert T.cuda.current_stream()==T.cuda.default_stream()
    status=lib.propagate(v.data_ptr(),phase.data_ptr(),masks.data_ptr(),weights.data_ptr(),
                         edge_slots,b,n,steps,angle)
    if status: raise RuntimeError(f'CUDA kernel error {status}')
    return v

def product(z,phi):
    b,n=z.shape
    local=np.stack([np.sqrt((1+z)/2),np.exp(1j*phi)*np.sqrt((1-z)/2)],axis=-1)
    p=T.as_tensor(local,device='cuda')
    def part(indices):
        v=T.ones((b,1),device='cuda',dtype=T.complex128)
        for i in indices:
            v=(p[:,i,:,None]*v[:,None]).reshape(b,-1)
        return v
    a=part(range(n//2))
    d=part(range(n//2,n))
    return (d[:,:,None]*a[:,None,:]).reshape(b,-1)

def exact_cpu(x,J,steps,angle):
    n=len(J)
    z=1-2*((np.arange(2**n)[:,None] >> np.arange(n)) & 1)
    phase=np.exp(-.5j*DT*np.sum((z@J)*z,axis=1))
    for _ in range(steps):
        x=x*phase
        for i in range(n):
            x=np.cos(angle)*x-1j*np.sin(angle)*x[np.arange(len(x))^(1<<i)]
    return x

def check(rank):
    rng=np.random.default_rng(2314+rank)
    J=graphs(16,[0,1],rng)
    S=rng.choice([-1.,1.],(2,64,16))
    assert np.max(np.abs(fit(S,readout(J,S))-J))<1e-12
    p=product(S[:,0]/np.sqrt(2),np.pi/2)
    out=evolve(p,J,1,0.).cpu().numpy()
    got=np.empty((2,16),complex)
    for i in range(16):
        v=out.reshape(2,-1,2,1<<i)
        z=2*(v[:,:,0].conj()*v[:,:,1]).sum((1,2))
        got[:,i]=-1j*z
    err=np.max(np.abs(got-readout(J,S[:,:1])[:,0]))
    assert err<1.e-12,err
    expected=np.array([exact_cpu(a,j,3,ANGLE) for a,j in zip(p.cpu().numpy(),J)])
    diff=np.max(abs(evolve(p,J,3).cpu().numpy()-expected))
    assert diff<1e-12
    print('readout, state vector errors',err,diff,flush=True)

def obs(v,n):
    b=len(v)
    p=v.abs().square_()
    norm=p.sum(1)
    # Exact mean Z on every site via two small marginal distributions.
    k=n//2
    t=p.reshape(b,2**(n-k),2**k)
    out=[]
    for r,x in [(k,t.sum(1)),(n-k,t.sum(2))]:
        j=T.arange(1<<r,device=v.device)[:,None]
        A=(1-2*((j>>T.arange(r,device=v.device))&1)).double()
        out.append(x@A)
    return norm,T.cat(out,dim=1)

def forecasts(J,ests,rng):
    b,n,_=J.shape
    all_data=[]
    for kind in ('product','haar'):
        if kind=='product':
            v=product(rng.uniform(-1,1,(b,n)),rng.uniform(0,2*np.pi,(b,n)))
        else:
            v=T.randn(b,1<<n,dtype=T.complex128,device='cuda')
            v.div_(T.linalg.vector_norm(v,dim=1,keepdim=True))
        truth=evolve(v,J)
        norm,z=obs(truth,n)
        data=[]
        for est in ests:
            pred=evolve(v,est)
            norm2,z2=obs(pred,n)
            fid=(truth.conj()*pred).sum(1).abs().square()
            rmse=(z-z2).square().mean(1).sqrt()
            drift=T.maximum((norm-1).abs(),(norm2-1).abs())
            data.append(T.stack([fid,rmse,drift],1))
            del pred
        all_data.append(T.stack(data,1).cpu().numpy())
        del truth,v
    f=np.stack(all_data,1)
    assert np.isfinite(f).all() and f[:,:,:,2].max()<1e-9 and f[:,:,:,0].max()<1+1e-9
    return f

def experiment(n,b,rank,k):
    seed=20261217+n*100000+rank*1000+k
    rng=np.random.default_rng(seed)
    T.manual_seed(seed)
    labels=(np.arange(b)+rank)%2
    J=graphs(n,labels,rng)
    S=rng.choice([-1.,1.],(b,64,n))
    exact=readout(J,S)
    estimates={}
    scores=[]
    for shots in SHOTS:
        v=sample(exact,shots,rng)
        r=[]
        for m in M:
            est=fit(S[:,:m],v[:,:m])
            r.append(metrics(J,est))
            if shots==10000 and str(m) in CASES:
                estimates[str(m)]=est
            if shots==1000 and m==64: estimates['low_shots']=est
        scores.append(np.stack(r,axis=1))
    # Same total number of preparations as the 64-probe, 10k-shot setting.
    estimates['repeat4']=fit(S[:,:4],sample(exact[:,:4],160000,rng))
    # Blind the matching between prepared inputs and their measured outputs.
    estimates['shuffle']=fit(S,np.roll(sample(exact,10000,rng),1,axis=1))
    ests=[estimates[c] for c in CASES]
    f=forecasts(J,ests,rng)
    return dict(seed=seed,label=labels,scores=np.stack(scores,1),J=J,
                estimates=np.stack(ests,axis=1),forecasts=f,
                controls=np.stack([metrics(J,j) for j in ests],axis=1))

def run(rank,smoke):
    T.cuda.set_device(rank)
    check(rank)
    path=Path('results/spin')
    path.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for n,b,chunks in [(16,128,8),(25,2,64),(30,1,16)]:
        for k in range(chunks):
            target=path/f'n{n}_{rank}_{k}.npz'
            if not smoke and target.exists(): continue
            d=experiment(n,b,rank,k)
            print(n,b,k,'elapsed',time.monotonic()-start,'peak GiB',T.cuda.max_memory_allocated()/2**30,
                  'mean F',d['forecasts'][:,0,:,0].mean(0),flush=True)
            if smoke: return
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**d,cases=CASES,M=M,shots=SHOTS)
            tmp.replace(target)
        T.cuda.empty_cache()
if __name__=='__main__': run(int(sys.argv[1]),'--test' in sys.argv)
