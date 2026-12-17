"""Search all subsets that pass a common-isometry necessary condition.
This module receives anonymous complex amplitudes only, in a fixed Z basis.
"""
import numpy as np
import itertools as it
import torch as t
from engine import permute,moments

def screen(u,v):
    # Real and imaginary parts of <u|Z_i|v> for states with all Z means zero.
    x=moments((u+v).contiguous())[0,:,2].cpu().numpy()/2
    y=moments((u+1j*v).contiguous())[0,:,2].cpu().numpy()/2
    return np.hypot(x,y)

def reduce_to(rho,subset):
    n=len(rho).bit_length()-1
    other=[i for i in range(n) if i not in subset]
    def bits(ids):
        return sum([((np.arange(1<<len(ids))>>j)&1)<<i for j,i in enumerate(ids)],
                   np.zeros(1<<len(ids),int))
    x=bits(other)[:,None]+bits(subset)[None]
    return rho[x[:,:,None],x[:,None,:]].sum(0)

def paths(rho,tol=1e-9):
    # Necessary for a time-independent step even with arbitrary phase conventions.
    D=len(rho)
    A=np.abs(rho)*D
    if abs(A.diagonal()-1).max()>tol:return []
    i,j=np.triu_indices(D,1)
    values=A[i,j]
    ans=[]
    # A valid ordering has a path of D-1 links with the same magnitude,
    # and that same property at every longer lag.
    for v in np.unique(values):
        ok=np.abs(values-v)<=tol
        if ok.sum()<D-1:continue
        edges=[[] for _ in range(D)]
        for x,y in zip(i[ok],j[ok]):edges[x].append(y);edges[y].append(x)
        if min(map(len,edges))<1:continue
        start=[a for a in range(D) if len(edges[a])==1]
        if len(start)>2:continue
        def walk(r):
            if len(r)==D:
                p=min(tuple(r),tuple(r[::-1]))
                if p not in ans:ans.append(p)
                return
            for y in edges[r[-1]]:
                if y in r:continue
                if any(abs(A[r[-d],y]-A[r[0],r[d]])>tol for d in range(1,len(r))): continue
                walk(r+[int(y)])
        for a in (start[:1] if start else range(D)):walk([a])
        if ans:break
    return ans

def group(w,ids):
    N=w.shape[1].bit_length()-1
    order=np.r_[np.setdiff1d(np.arange(N),ids),ids]
    return permute(w,order).reshape(len(w),1<<len(ids),-1)

def candidates(u,v):
    scores=screen(u,v)
    ids=np.flatnonzero(scores<1e-10)
    w=group(u,ids)[0]
    rho=(w@w.mH).cpu().numpy()
    out=[]
    sizes=[]
    for k in range(1,len(ids)+1):
        valid=0
        for c in it.combinations(range(len(ids)),k):
            routes=paths(reduce_to(rho,c))
            if routes:
                out.append((ids[list(c)],np.array(routes[0])));valid+=1
        sizes.append(valid)
    top=[p for p in out if not any(set(p[0])<set(q[0]) for q in out)]
    return top,scores,np.array(sizes),rho

def fit_phase(u,ids,order):
    # Coherent diagonal-step tomography from ratios at 0, single and double flips.
    w=group(u,ids)[0]
    n=w.shape[-1].bit_length()-1
    i,j=np.triu_indices(n,1)
    keys=np.r_[0,1<<np.arange(n),(1<<i)+(1<<j)]
    phase=-np.angle((w[order[1],keys]/w[order[0],keys]).cpu().numpy())
    wrap=lambda a:np.angle(np.exp(1j*a))
    fields=wrap(phase[1:n+1]-phase[0])
    J=np.zeros((n,n))
    J[i,j]=wrap(phase[n+1:]-phase[0]-fields[i]-fields[j])
    J[abs(J)<1e-8]=0.
    return J+J.T,fields
