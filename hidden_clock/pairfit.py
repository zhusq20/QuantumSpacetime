"""Extra tomography of inferred clock bits, without access to preparation labels."""
from functools import reduce
import numpy as np
from find import select
P=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
def op(n,mapping):
    return reduce(np.kron,[mapping.get(j,np.eye(2)) for j in reversed(range(n))])
def get_pairs(rho,m,rng):
    n=rho.shape[1].bit_length()-1
    ops=np.array([op(n,{i:a,j:b}) for i in range(n) for j in range(i+1,n) for a in P for b in P])
    if not len(ops):return {}
    proj=(rho.reshape(len(rho),-1)@ops.transpose(0,2,1).reshape(len(ops),-1).T).real
    if m: proj=2*rng.binomial(m,np.clip(.5*(1+proj),0,1))/m-1
    out={}
    for (i,j),a in zip(zip(*np.triu_indices(n,1)),proj.reshape(len(rho),-1,3,3).transpose(1,0,2,3)):
        out[i,j]=a;out[j,i]=a.transpose(0,2,1)
    return out

def refine(raw,rho,m=None,rng=None):
    ids,axes,_,ev=select(raw,m)
    pair=get_pairs(rho,m,rng)
    n=len(ids)
    # Seed from a well determined axis, then use all cross-correlations.
    x=axes[ids].copy()
    fixed=set()
    gap=[]
    for _ in range(n):
        best=-np.inf
        for i in range(n):
            if i in fixed:continue
            A=np.concatenate([raw[:,ids[i]]]+[pair[i,j]@x[j] for j in sorted(fixed)])
            U,S,V=np.linalg.svd(A,full_matrices=False)
            if S[1]>best: best=S[1];choice=i;vec=V[-1]
        gap.append(best)
        fixed.add(choice)
        x[choice]=vec
    for _ in range(5):
        for i in range(n):
            A=np.concatenate([raw[:,ids[i]]]+[pair[i,j]@x[j] for j in range(n) if j!=i])
            x[i]=np.linalg.svd(A,full_matrices=False)[2][-1]
    axes[ids]=x
    return ids,axes,np.array(gap)
