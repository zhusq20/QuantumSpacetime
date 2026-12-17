"""Two equal data sets with incompatible locality. Also check the diagonal single-reference case."""
from pathlib import Path
import numpy as np
import torch as t
import csv,time,sys
from guard import start,ready
from prepare import rr,haar,norm,interaction,C,array
from plans import cases

def trial(seed,dimensions,one):
    rng=rr(seed)
    T=dimensions[0];ds=dimensions[1:];n=len(ds)
    M=int(np.prod(ds));D=T*M
    ring=sorted([(0,n-1)]+[(i,i+1) for i in range(n-1)])
    hub=[(0,i) for i in range(1,n)]
    W=haar(D)
    # Clock readings as a subspace of rank M. A pure preparation has M complex coordinates.
    X=norm(t.randn((M,72),device='cuda',dtype=C))
    if one:
        ha=interaction(ds,ring,rng,True)
        hb=interaction(ds,hub,rng,True)
        tt=t.arange(T,device='cuda')[:,None]
        order=rng.permutation(T)
        while np.all(np.abs(np.diff(order))==1):order=rng.permutation(T)
        tb=t.as_tensor(order,device='cuda')[:,None]
        pa=t.exp(-1j*tt*ha)
        pb=t.exp(-1j*tb*hb)
        V=W*(pa*pb.conj()).flatten()
        ref=array(rng.permutation(np.linspace(.30,1.70,D))/D)
        a=(W*ref)@W.mH
        b=(V*ref)@V.mH
        err_ref=float(t.linalg.norm(a-b)/t.linalg.norm(a))
        y=(pa[:,:,None]*X).reshape(D,-1)
        z=(pb[:,:,None]*X).reshape(D,-1)
        # Projection outside the original clock algebra of a new off-diagonal clock operator.
        extra=float(t.sqrt(1-abs(((pa[0]*pb[0].conj())*(pa[1].conj()*pb[1])).mean())**2))
        overlap=1.
    else:
        ua,_=interaction(ds,ring,rng)
        ub,_=interaction(ds,hub,rng)
        # Q fixes the uniform vector but rotates its orthogonal complement.
        f=t.fft.fft(t.eye(T,device='cuda',dtype=C),norm='ortho')
        z=t.eye(T,device='cuda',dtype=C)
        z[1:,1:]=haar(T-1)
        Q=f@z@f.mH
        a=t.eye(M,device='cuda',dtype=C);b=a
        aa=[];bb=[]
        for i in range(T):
            aa.append(a);bb.append(b);a=ua@a;b=ub@b
        A=t.stack(aa);B=t.stack(bb)
        y=(A@X).reshape(D,-1);z=(B@X).reshape(D,-1)
        w=W.reshape(D,T,M).permute(1,0,2)@A
        w=(Q.T@w.reshape(T,-1)).reshape(T,D,M)@B.mH
        V=w.permute(1,0,2).reshape(D,D)
        overlap=float(Q.abs().square().max())
        extra=float('nan');err_ref=float('nan')
    left=(W@y)/np.sqrt(T);right=(V@z)/np.sqrt(T)
    err=t.linalg.vector_norm(left-right,dim=0)
    unit=float(t.linalg.norm(V.mH@V-t.eye(D,device='cuda',dtype=C))/np.sqrt(D))
    # Gauge-invariant purity of the change of coordinates across clock and matter.
    L=(W.mH@V).reshape(T,M,T,M).transpose(1,2).reshape(T*T,M*M)
    z=L@L.mH/D
    purity=float(z.abs().square().sum())
    return dict(D=D,T=T,n=n,ring=n,hub=n-1,ref=int(one),seed=seed,purity=purity,
              train_max=float(err[:64].max()),unseen_max=float(err[64:].max()),unitary=unit,
              rho_error=err_ref,largest_pointer_overlap=overlap,clock_outside=extra)
def main(rank):
    start(rank)
    target=Path('results/twins')
    target.mkdir(exist_ok=True)
    now=time.monotonic()
    jobs=cases()[rank::8]
    with open(target/f'{rank}.csv','w') as f:
        for count,(q,i,dims) in enumerate(jobs):
            if count%8==0:ready()
            for tag in (False,True):
                out=trial(216564+q*1000+i,dimensions=dims,one=tag)
                if not count and not tag:w=csv.DictWriter(f,fieldnames=out);w.writeheader()
                w.writerow(out);f.flush()
            print(count,out['D'],time.monotonic()-now,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
