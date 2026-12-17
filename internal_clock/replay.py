"""Fit using local observations only. Independent predictions on an unseen state."""
import sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch as t
from infer import fit
from decode import observe, CACHE
from state import input_state, simulate, check
from generate import CASES

def rematch(a,est):
    # Match all anonymous outcomes to predicted moments on eight of the same
    # initial preparations. No new measurement or access to the stored order.
    r,b,j,h=est
    S=np.sign(a[r[0],:8,:,2])
    n=len(j)
    step=min(8,max(1,2**(25-n)))
    pred=[]
    for k in range(0,8,step):
        sig=simulate(input_state(S[k:k+step]),j,h,b,32,True)
        pred.append(sig.cpu().numpy()[...,:3])
    pred=np.concatenate(pred,axis=1)
    dist=((pred[:,None]-a[None,:,:8])**2).mean((2,3,4))
    return linear_sum_assignment(dist)[1],dist

def heldout(n,seed,est,z,refined):
    t.manual_seed(seed)
    x=t.randn((1,1<<n),device='cuda',dtype=t.complex128)
    x/=t.linalg.vector_norm(x)
    order,beta,j,h=est
    true_order=z['perm']
    # Retain predicted trajectory and stream the independent true trajectory.
    _,w=simulate(x,j,h,beta,32,True,True)
    f=[]
    for step in range(32):
        if step: x=simulate(x,z['J'],z['h'],z['angle'],1)
        # One entry per hypothesized time, including wrong alignments.
        f.append(t.mv(w[:,0,:],x[0].conj()).abs().square())
    F=t.stack(f).cpu().numpy()
    assert np.isfinite(F).all() and F.max()<1+1e-9
    return F, np.stack([F[true_order[r],np.arange(32)] for r in (order,refined)])

def run(rank):
    t.cuda.set_device(rank)
    out=Path('results/replay')
    out.mkdir(exist_ok=True)
    start=time.monotonic()
    for n,count in CASES.items():
        for k in range(rank,count,8):
            key=f'{n}_{k}'
            target=out/f'{key}.npz'
            if target.exists(): continue
            rng=np.random.default_rng(12170000+n*10000+k)
            obs=observe(np.load(CACHE/f'{key}.npy'),10000,rng)
            est=fit(obs)
            refined,dist=rematch(obs,est)
            # Sealed truth is opened only now for scoring.
            with np.load(f'results/sealed/{key}.npz') as d: z=dict(d)
            with np.load(f'results/blind/{key}.npz') as d:
                assert np.array_equal(est[0],d['route'][0])
                assert abs(est[1]-d['angle'][0])<1e-6
            seed=8110000+n*10000+k
            F,aligned=heldout(n,seed,est,z,refined)
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,seed=seed,route=refined,dist=dist,F=F,aligned=aligned)
            tmp.replace(target)
            if k//8%4==0: print(n,k,time.monotonic()-start,t.cuda.max_memory_allocated()/2**30,flush=True)
        t.cuda.empty_cache()
    print('Completed',time.monotonic()-start)
if __name__=='__main__': run(int(sys.argv[1]))
