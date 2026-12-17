"""Preparation only. Labels do not cross the interface to find.py."""
import numpy as np
import torch as t
from engine import evolve,rotate,product,permute
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
P=np.stack((X,Y,Z))

def rotations(n,rng):
    a=rng.normal(size=(n,4));a/=np.linalg.norm(a,axis=1,keepdims=True)
    return np.array([w*np.eye(2)-1j*(x*X+y*Y+z*Z) for w,x,y,z in a])

def create(N,k,index,states=64):
    seed=281120000+N*10000+index
    g=np.random.default_rng(seed)
    n=N-k
    sites=np.arange(n)
    # A random cycle plus two additional neighbours, with disordered couplings.
    p=g.permutation(n); J=np.zeros((n,n))
    for hop in (1,2):
        J[p,p[(sites+hop)%n]]=g.choice([-1,1],n)*g.uniform(.063,.153,n)
    J+=J.T.copy()
    h=g.uniform(-.0216,.0216,n);beta=g.uniform(.22,.47)
    R=rotations(N,g)
    order=g.permutation(N)
    tau=g.permutation(1<<k)
    u=g.normal(size=(states,n,2))+1j*g.normal(size=(states,n,2))
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    return dict(seed=seed,J=J,h=h,beta=beta,R=R,order=order,tau=tau,u=u)

def chunks(z):
    N=len(z['order'])
    b=min(len(z['u']),2**(30-N))
    for a in range(0,len(z['u']),b):
        v=product(z['u'][a:a+b])
        w=evolve(v,z['J'],z['h'],z['beta'],len(z['tau']),True)
        del v
        y=permute(w,z['order'],z['tau'])
        del w
        y.mul_(len(z['tau'])**-.5)
        rotate(y,z['R'])
        yield y
        del y

def reference(z):
    # True rotation maps local Pauli coordinates to anonymous coordinates.
    return np.array([[[np.trace(x@r@y@r.conj().T).real/2 for y in P] for x in P] for r in z['R']])
