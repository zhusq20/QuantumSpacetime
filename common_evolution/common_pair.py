"""One fixed pair A/B for the entire grid, including excited eigenstates.
Also vary clock time and size on a fixed subgrid of the ground-state experiment."""
import sys, time
from pathlib import Path
import numpy as np
import torch as T
from pockets import N,L,SIDE,boundaries,setup,counts,compute

def fixed(data,a,b):
    m,x,mods=data
    occ=(m>T.as_tensor(a[:,None],device='cuda'))&(m<=T.as_tensor(b[:,None],device='cuda'))
    out=[]
    for factor in mods:
        phase=(64*x*factor)[None].expand_as(occ)
        psi=T.fft.ifft(T.polar(occ.double(),phase))
        p=psi.abs().square_().div_(occ.double().mean(1,keepdim=True))
        w,err=counts(p)
        out.append(T.cat([w,err[:,None]],dim=1))
        del p,psi
    return T.cat(out,dim=1)

def main(rank):
    T.set_default_dtype(T.float64)
    T.cuda.set_device(rank)
    start=time.monotonic()
    path=Path('results/common_pair')
    path.mkdir(parents=True,exist_ok=True)
    data=setup(N,L)
    m,x,_=data
    data=(m,x,[1+.6*T.cos(((m*d)%N)*(2*np.pi/N)) for d in (4,L)])
    for chunk in range(rank,64,8):
        target=path/f'{chunk:02d}.npz'
        if target.exists(): continue
        ids=np.arange(16384*chunk,16384*(chunk+1))
        a,b=boundaries(ids)
        vals=T.cat([fixed(data,a[k:k+256],b[k:k+256]) for k in range(0,len(ids),256)]).cpu().numpy()
        assert np.isfinite(vals).all() and vals[:,[3,7]].max()<1e-9
        np.savez(target,ids=ids,A=vals[:,:3].astype(np.int32),B=vals[:,4:7].astype(np.int32),norm_error=vals[:,[3,7]])
        print(rank,chunk,time.monotonic()-start,flush=True)
    # Include the near-symmetric corner and all of the grid points that missed 2x.
    ids=np.arange(SIDE**2).reshape(SIDE,SIDE)[7::8,7::8].ravel()
    extra=[]
    for chunk in range(256):
        with np.load('results/pockets/%03d.npz'%chunk) as z:
            extra.extend(z['ids'][(z['WL'][:,2]<2*z['W8'][:,2])|(z['WL'][:,0]<=z['W8'][:,0])])
    ids=np.union1d(ids,np.array(extra,dtype=int))[rank::8]
    lo,hi=boundaries(ids)
    for n,l in [(N,L),(4*N,2*L)]:
        data=setup(n,l)
        # Same occupied fractions. Midpoints on the finer grid are shifted by -1/2 of its spacing.
        a,b=[v if n==N else 4*v+1 for v in (lo,hi)]
        for t in [16,32,64,128]:
            vals=T.cat([compute(data,a[k:k+64],b[k:k+64],t) for k in range(0,len(a),64)]).cpu().numpy()
            assert np.isfinite(vals).all() and vals[:,[3,8]].max()<1e-9 and not vals[:,[4,9]].any()
            np.savez(path/f'check_{rank}_{n}_{t}.npz',ids=ids,values=vals)
    print('done',rank,time.monotonic()-start,flush=True)
if __name__=='__main__': main(int(sys.argv[1]))
