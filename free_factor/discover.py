"""Blind tensor factorization. Inputs are two unpartitioned density matrices."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
import torch as t

class Rejected(ValueError):
    pass

def coordinates(graph):
    # In a Cartesian product of complete graphs, root neighbours split into
    # one clique per factor. A neighbour one step closer names its coordinate.
    N=len(graph)
    deg=graph.sum(1)
    if deg.min()!=deg.max() or not 2<=deg[0]<N-1:raise Rejected('degree')
    nb=np.flatnonzero(graph[0])
    cnt,labels=connected_components(csr_matrix(graph[np.ix_(nb,nb)]),directed=False)
    ds=(np.bincount(labels)+1).tolist()
    if cnt<2 or np.prod(ds,dtype=object)!=N:raise Rejected('dimension')
    dist=shortest_path(csr_matrix(graph),indices=np.r_[0,nb],unweighted=True,directed=False)
    if np.isinf(dist).any():raise Rejected('connectivity')
    coords=np.zeros((cnt,N),int)
    for j,d in enumerate(ds):
        v=dist[1:][labels==j]<dist[0]
        if (v.sum(0)>1).any():raise Rejected('ambiguous vertex')
        coords[j]=np.arange(1,d)@v
    idx=np.ravel_multi_index(coords,ds)
    if len(np.unique(idx))!=N:raise Rejected('collision')
    x,y=np.nonzero(np.triu(graph,1))
    if not ((coords[:,x]!=coords[:,y]).sum(0)==1).all():raise Rejected('not Cartesian')
    return ds,np.argsort(idx)

def factor(first,second):
    # Compute -log(second) in the nondegenerate eigenbasis of first.
    ev,V=t.linalg.eigh(first)
    q,S=t.linalg.eigh(second)
    if float(q.min())<=0:raise Rejected('positivity')
    Z=V.mH@S
    h=(Z*(-q.log()))@Z.mH
    h.fill_diagonal_(0.)
    mag=h.abs()
    graph=(mag>.4*mag.max(1).values.median()).cpu().numpy()
    ds,ix=coordinates(graph)
    # Align phases using all edges toward the root. For noiseless data,
    # changing any site from level 0 to level j has a fixed phase.
    x=np.indices(ds).reshape(len(ds),-1)
    N=len(ix);ok=x!=0
    k,j=np.nonzero(ok)
    p=j-x[k,j]*(N//np.cumprod(ds))[k]
    w=h[ix[p],ix[j]].cpu().numpy()
    g=np.ones(N,complex)
    weight=ok.sum(0)
    for d in range(1,len(ds)+1):
        z=weight[j]==d
        s=np.zeros(N,complex)
        np.add.at(s,j[z],g[p[z]]*w[z].conj())
        mask=weight==d
        g[mask]=s[mask]/np.maximum(abs(s[mask]),1e-25)
    return ds,V[:,ix]*t.as_tensor(g,device=V.device)
