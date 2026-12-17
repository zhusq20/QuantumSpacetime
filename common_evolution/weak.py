"""Weak channels, original N=L^2+2, all integer times 1..512."""
import sys,time
from pathlib import Path
import numpy as np
import torch as T
from pockets import counts

SIZES=[140,272,500,1048,1856,4220,8240]
ETAS=[0.,1/128,1/64,1/32,1/16,1/8,1/4,1.]

def run(rank):
    T.cuda.set_device(rank)
    T.set_default_dtype(T.float64)
    path=Path('results/weak')
    path.mkdir(parents=True, exist_ok=True)
    start=time.monotonic()
    # Interleave times, so there is no size imbalance.
    times=np.arange(1+rank,513,8)
    tt=T.as_tensor(times[:,None],device='cuda')
    for l in SIZES:
        target=path/f'{l}-{rank}.npz'
        if target.exists(): continue
        n=l*l+2
        m=T.arange(n,device='cuda')
        m=T.minimum(m,n-m)
        occ=(m<=n//4).double()
        x=T.cos((2*np.pi/n)*m)
        a=-x*(1+.6*T.cos((m*4 % n)*(2*np.pi/n)))
        b=-x*(1+.6*T.cos((m*l % n)*(2*np.pi/n)))
        del x,m
        batch=min(64,2**max(0,int(np.floor(np.log2(300000000/n)))))
        all_rows=[]
        for eta in ETAS:
            e=a+(b-a)*eta
            assert T.equal(e<0,occ.bool()) and not T.any(e==0)
            row=[]
            for time_chunk in tt.split(batch):
                phase=-time_chunk*e
                psi=T.fft.ifft(T.polar(occ.expand_as(phase),phase))
                p=psi.abs().square_().mul_(2.)
                del phase,psi
                w,err=counts(p)
                row.append(T.cat([w,err[:,None]],dim=1))
                del p
            all_rows.append(T.cat(row))
        vals=T.stack(all_rows).cpu().numpy()
        assert np.isfinite(vals).all() and vals[:,:,3].max()<1e-9
        tmp=target.with_suffix('.tmp.npz')
        np.savez(tmp,L=l,t=times,eta=ETAS,W=vals[:,:,:3].astype(np.int32),norm_error=vals[:,:,3])
        tmp.replace(target)
        print(rank,l,n,batch,vals[:,:,3].max(),T.cuda.max_memory_allocated()/2**30,time.monotonic()-start,flush=True)
        del a,b,occ,e
        T.cuda.empty_cache()

if __name__=='__main__': run(int(sys.argv[1]))
