"""Build the stationary clock-matter histories. Keep sealed truth separate."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch as t
from state import check,graph,input_state,simulate
CACHE=Path(os.environ.get('CLOCK_CACHE','cache'))
CASES={27:32,25:128,20:128,16:512}

def create(n,k):
    seed=720260000+n*10000+k
    model,inputs,labels=[np.random.default_rng(a) for a in np.random.SeedSequence(seed).spawn(3)]
    kind=(k+k//8)%2
    J=graph(n,kind,model)
    h=model.uniform(-.0216,.0216,n)
    angle=model.uniform(.18,.48)
    S=inputs.choice([-1.,1.],size=(64,n))
    # Map outcome ID -> true position. No marker of the first or last position.
    perm=labels.permutation(32)
    return dict(seed=seed,kind=kind,J=J,h=h,angle=angle,S=S,perm=perm)

def produce(n,k):
    z=create(n,k)
    rows=[]
    for group in np.split(z['S'],min(64,max(1,2**(n-19)))):
        v=input_state(group)
        signal=simulate(v,z['J'],z['h'],z['angle'],32,history=True)
        rows.append(signal)
    x=t.cat(rows,dim=1).cpu().numpy()
    e=float(np.max(abs(x[...,3]-1)))
    assert np.isfinite(x).all() and e<1e-10
    x=x[z['perm'],:,:,:3]
    # Inference gets only randomly indexed, conditional moment data.
    path=CACHE/f'{n}_{k}.npy'
    tmp=path.with_suffix('.pending.npy')
    np.save(tmp,x)
    tmp.replace(path)
    np.savez(f'results/sealed/{n}_{k}.npz',**z,max_norm_error=e)

def run(rank):
    check(rank)
    CACHE.mkdir(exist_ok=True,parents=True)
    Path('results/sealed').mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for n,count in CASES.items():
        for k in range(rank,count,8):
            if (CACHE/f'{n}_{k}.npy').exists() and Path(f'results/sealed/{n}_{k}.npz').exists(): continue
            produce(n,k)
            if n>=25 or (k//8)%8==0:
                print('n k elapsed peak_GiB',n,k,time.monotonic()-start,t.cuda.max_memory_allocated()/2**30,flush=True)
        t.cuda.empty_cache()
    print('Finished',time.monotonic()-start)
if __name__=='__main__': run(int(sys.argv[1]))
