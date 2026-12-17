"""Robustness check. Same systems, hidden static fields inside the diagonal layer."""
import time, sys
from pathlib import Path
import numpy as np
import torch as T
from spin import DT, fit, readout, sample, metrics, evolve

def run(rank):
    T.cuda.set_device(rank)
    start=time.monotonic()
    path=Path('results/fields')
    path.mkdir(exist_ok=True)
    for n,chunks in [(16,8),(25,64),(30,16)]:
        for k in range(chunks):
            filename=f'n{n}_{rank}_{k}.npz'
            target=path/filename
            if target.exists(): continue
            with np.load(Path('results/spin')/filename) as z:
                J,seed=z['J'],int(z['seed'])+5000000
            b=len(J)
            rng=np.random.default_rng(seed)
            T.manual_seed(seed)
            S=rng.choice([-1.,1.],(b,64,n))
            h=rng.uniform(-.12,.12,(b,n))
            ex=readout(J,S)*np.exp(2j*DT*h[:,None])
            v=sample(ex,10000,rng)
            j0=fit(S,v)
            X=np.concatenate([np.ones((b,64,1)),S],axis=-1)
            coeff=np.linalg.pinv(X,rcond=1e-10)@np.angle(v)
            h1=coeff[:,0]/(2*DT)
            j1=fit(S,v*np.exp(-2j*DT*h1[:,None]))
            psi=T.randn(b,1<<n,dtype=T.complex128,device='cuda')
            psi.div_(T.linalg.vector_norm(psi,dim=1,keepdim=True))
            y=evolve(psi,J,fields=h)
            records=[]
            for est,field in [(j0,None),(j1,h1)]:
                pred=evolve(psi,est,fields=field)
                f=(y.conj()*pred).sum(1).abs().square()
                err=T.maximum((y.abs().square().sum(1)-1).abs(),(pred.abs().square().sum(1)-1).abs())
                assert err.max()<1e-9
                records.append(np.column_stack([metrics(J,est),f.cpu().numpy(),err.cpu().numpy()]))
                del pred
            del psi,y
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,seed=seed,h=h,h1=h1,metrics=np.stack(records,1))
            tmp.replace(target)
            if k%8==0 or n==30: print(n,k,time.monotonic()-start,flush=True)
        T.cuda.empty_cache()

if __name__=='__main__': run(int(sys.argv[1]))
