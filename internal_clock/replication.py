"""New cohort. Same estimator, shot budget and replay, irregular non-lattice connectivity."""
import sys,time
from pathlib import Path
import numpy as np
import torch as t
from state import input_state,simulate
from decode import observe,audit
from infer import fit
from replay import rematch,heldout

def irregular(g,n):
    # Connected by construction. A random spanning path plus random edges.
    v=g.permutation(n)
    e={tuple(sorted(pair)) for pair in zip(v,v[1:])}
    degree=np.bincount(np.array(list(e)).ravel(),minlength=n)
    while len(e)<2*n:
        i,j=sorted(g.choice(n,size=2,replace=False))
        if (i,j) in e or max(degree[i],degree[j])>=7: continue
        degree[[i,j]]+=1
        e.add((i,j))
    a,b=np.array(sorted(e)).T
    J=np.zeros((n,n))
    J[a,b]=g.choice([-1,1],len(e))*g.uniform(.063,.153,len(e))
    return J+J.T

def run(rank):
    t.cuda.set_device(rank)
    p=Path('results/replication')
    p.mkdir(exist_ok=True)
    n=24
    start=time.monotonic()
    for k in range(rank,128,8):
        dest=p/f'{k}.npz'
        if dest.exists():continue
        seed=98270000+k
        g=np.random.default_rng(seed)
        J=irregular(g,n)
        z=dict(J=J,h=g.uniform(-.0216,.0216,n),angle=g.uniform(.18,.48),perm=g.permutation(32))
        S=g.choice([-1.,1.],size=(64,n))
        rows=[]
        for group in np.split(S,32):
            sig=simulate(input_state(group),J,z['h'],z['angle'],32,True)
            rows.append(sig)
        x=t.cat(rows,1).cpu().numpy()
        assert abs(x[...,3]-1).max()<1e-10
        a=observe(x[z['perm'],:,:,:3],10000,np.random.default_rng(seed+1111))
        est=fit(a)
        route,dist=rematch(a,est)
        F,aligned=heldout(n,seed+2222,est,z,route)
        score=audit(est,z)
        np.savez_compressed(dest,**z,seed=seed,S=S,predJ=est[2],predh=est[3],predangle=est[1],
                            base_route=est[0],route=route,F=F,aligned=aligned,score=score)
        print(k,time.monotonic()-start,flush=True)
if __name__=='__main__': run(int(sys.argv[1]))
