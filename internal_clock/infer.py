"""No clock order, Hamiltonian, initial patterns, timing metadata or geometry in the interface."""
import numpy as np
from scipy.optimize import minimize_scalar

def path(cost):
    # Extend directed segments in ascending order of local mismatch.
    m=len(cost)
    before=np.full(m,-1)
    after=before.copy()
    for k in np.argsort(cost.ravel()):
        a,b=divmod(int(k),m)
        if a==b or after[a]!=-1 or before[b]!=-1: continue
        end=b
        while after[end]!=-1: end=after[end]
        if end==a: continue
        after[a]=b
        before[b]=a
    route=[int(np.flatnonzero(before==-1)[0])]
    while after[route[-1]]!=-1: route.append(after[route[-1]])
    assert len(route)==m
    return np.array(route)

def order_clock(obs):
    m=len(obs)
    y,z=(obs[...,j].reshape(m,-1) for j in [1,2])
    d=z.shape[1]
    zz=(z@z.T)/d
    zy=(z@y.T)/d
    yy=(y*y).mean(1)
    def cost(phi):
        c=np.cos(phi); s=np.sin(phi)
        dest=c*c*zz.diagonal()+s*s*yy-2*s*c*zy.diagonal()
        distance=zz.diagonal()[:,None]+dest-2*(c*zz-s*zy)
        np.fill_diagonal(distance,np.inf)
        return distance
    # Search all signs and both directions. Drop one unmatched destination.
    grid=np.linspace(-np.pi,np.pi,128,endpoint=False)
    c=np.cos(grid)[:,None,None]
    s=np.sin(grid)[:,None,None]
    r2=zz.diagonal()[:,None]+c*c*zz.diagonal()+s*s*yy-2*s*c*zy.diagonal()-2*(c*zz-s*zy)
    r2[:,np.arange(m),np.arange(m)]=np.inf
    best=r2.min(1)
    phi=grid[np.argmin(best.sum(1)-best.max(1))]
    for _ in range(2):
        route=path(cost(phi))
        def obj(a):
            return cost(a)[route[:-1],route[1:]].mean()
        phi=minimize_scalar(obj,bounds=(phi-.1,phi+.1),method='bounded',options={'xatol':1e-10}).x
    return path(cost(phi)),phi/2

def interactions(obs,route,angle):
    # The first product states are inferred from their measured signs.
    S=np.sign(obs[route[0],:,:,2])
    X=np.column_stack([np.ones(len(S)),S])
    x,y,z=np.moveaxis(obs[route[1]],-1,0)
    signal=np.cos(2*angle)*y+np.sin(2*angle)*z-1j*x
    B=np.linalg.pinv(X,rcond=1e-9)@np.angle(signal)
    h=B[0]/2
    Q=(B[1:]+B[1:].T)/2
    J=np.arctan(np.sqrt(2)*np.tan(np.clip(Q,-.28,.28)))/2
    np.fill_diagonal(J,0.)
    J[np.abs(J)<.0315]=0.
    return J,h

def fit(obs):
    route,angle=order_clock(obs)
    J,h=interactions(obs,route,angle)
    return route,angle,J,h
