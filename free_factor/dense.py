"""Factor discovery from two dense spectra without single-site transition zeros."""
from discover import Rejected
import numpy as np
import torch as t

def classes(x,tol):
    order=np.argsort(x)
    values=x[order]
    ids=np.cumsum(np.r_[False,np.diff(values)>tol])
    out=np.empty_like(ids)
    out[order]=ids
    return out

def decompose(L,tol=1e-7):
    # Centered log-modulus rows add orthogonal functions of independent
    # column coordinates. Their labels and alphabet sizes are both unknown.
    D=len(L)
    if float(L.abs().min())<1e-15:raise Rejected('zero')
    X=L.abs().log()
    X-=X.mean(1,keepdim=True)
    X-=X[:1].clone()
    coords=[];ds=[];remaining=D
    while remaining>1:
        sq=X.square().mean(1)
        good=sq>tol**2
        if not t.any(good):raise Rejected('unresolved')
        pivot=t.argmin(sq.masked_fill(~good,float('inf')))
        a=(X@X[pivot]/(D*sq[pivot].sqrt())).cpu().numpy()
        labels=classes(a,tol)
        count=np.bincount(labels);k=len(count)
        if k<2 or remaining%k or not np.all(count==count[0]) or (not ds and k==D):
            raise Rejected('no repeated projection')
        # Subtract the orthogonal contribution just found, averaging over other sites.
        B=t.as_tensor((np.arange(k)[:,None]==labels).astype(float),device=L.device)
        mean=(B@X)/count[0]
        X=X-(mean[t.as_tensor(labels,device=L.device)]-mean[labels[0]])
        ds.append(k);coords.append(labels)
        remaining//=k
    ix=np.ravel_multi_index(coords,ds)
    if len(np.unique(ix))!=D or float(X.square().mean().sqrt())>tol:raise Rejected('non-Cartesian')
    return ds,np.argsort(ix)

def pairs(densities):
    from itertools import combinations
    vec=[t.linalg.eigh(a)[1] for a in densities]
    out=[]
    for i,j in combinations(range(len(vec)),2):
        L=vec[i].mH@vec[j]
        try:ds,ix=decompose(L)
        except Rejected:continue
        # One generic column fixes nonlocal phase gauges. A product of
        # per-factor phases is harmless. Prefer the best conditioned column.
        c=L.abs().min(0).values.argmax()
        F=vec[i][:,ix]*t.sgn(L[ix,c])
        out.append(((i,j),ds,F))
    return out
