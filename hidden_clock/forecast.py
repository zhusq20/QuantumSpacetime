"""Unseen pure-state predictions. The simulator retains the true model exclusively for scoring."""
import time,sys
from pathlib import Path
import numpy as np
import torch as t
from scipy.spatial.transform import Rotation
from audit import truth
from engine import evolve,rotate
from acquire import CASES
from source import P

def matrices(frame):
    # Build the spinor rotation corresponding to columns X,Y,Z of the fitted frame.
    q=Rotation.from_matrix(frame).as_quat()
    return q[:,3,None,None]*np.eye(2)-1j*np.einsum('na,aij->nij',q[:,:3],P)

def generate(v,F,J,h,beta,T):
    U=matrices(F)
    a=rotate(v.clone(),U.conj().transpose(0,2,1))
    y=evolve(a,J,h,beta,T,True).squeeze(1)
    return rotate(y,U)

def evaluate(N,i):
    name=f'{N}_{i}.npz'
    with np.load('results/predictions/'+name) as d:
        models={s:tuple(d[f'pair_{s}_'+k] for k in ['ids','axes','r','beta','F','J','h']) for s in ['exact','100000','10000']}
    with np.load('results/sealed/'+name) as d:z=dict(d)
    seed=920001+N*10000+i;t.manual_seed(seed)
    n=len(z['J']);T=len(z['tau'])
    v=t.randn((1,1<<n),device='cuda',dtype=t.complex128)
    v/=t.linalg.vector_norm(v)
    out=dict(seed=seed)
    a=None
    for s,(ids,ax,r,beta,F,J,h) in models.items():
        if not np.array_equal(ids,np.flatnonzero(z['order']>=n)):continue
        tick,j,q,R=truth(z,ids,ax)
        if a is None: a=generate(v,R,j,q,z['beta'],T)
        y=generate(v,F,J,h,beta,T)
        g=(a.conj()@y.T).abs().square().cpu().numpy()
        assert np.isfinite(g).all() and g.max()<1.00000001
        out['aligned'+s]=g[tick[r],np.arange(T)]
        out['sorted'+s]=np.diag(g)
        out['shuffle'+s]=g[np.roll(tick[r],1),np.arange(T)]
        del y
    return out
def main(rank):
    t.cuda.set_device(rank)
    root=Path('results/forecast')
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    for N,count in CASES.items():
        for i in range(rank,count,8):
            path=root/f'{N}_{i}.npz'
            if path.exists(): continue
            out=evaluate(N,i)
            np.savez(path,**out)
            if i//8%4==0: print(N,i,time.monotonic()-start,t.cuda.max_memory_allocated()/2**30,flush=True)
        t.cuda.empty_cache()
if __name__=='__main__':main(int(sys.argv[1]))
