"""Hidden models and dense, globally rotated preparations. Clock is coordinate 0 internally."""
import numpy as np
import torch as t
C=t.complex128
R=t.float64
def haar(d):
    q,r=t.linalg.qr(t.randn(d,d,device='cuda',dtype=C))
    return q*t.sgn(r.diagonal())[None,:]
def norm(x):
    return x/t.linalg.vector_norm(x,dim=0)
def array(x):
    return t.as_tensor(x,dtype=C,device='cuda')
def rand_herm(d,g):
    a=g.normal(size=(d,d))+1j*g.normal(size=(d,d))
    a=(a+a.conj().T)/2
    a-=np.eye(d)*np.trace(a)/d
    return a/np.linalg.norm(a)*np.sqrt(d)
def pairs(n,g):
    # Random tree followed by extra links, with no fixed degree.
    p=g.permutation(n)
    x=set(tuple(sorted((p[k],p[g.integers(k)]))) for k in range(1,n))
    y=[(i,j) for i in range(n) for j in range(i+1,n) if (i,j) not in x]
    for k in g.permutation(len(y))[:g.integers(0,max(1,len(y)))]: x.add(y[k])
    return sorted(x)
def embed(mats,ds):
    a=np.array([[1.]])
    for k,d in enumerate(ds):
        a=np.kron(a,mats.get(k,np.eye(d)))
    return a
def interaction(ds,edges,g,commuting=False):
    def draw(d):
        if not commuting:return rand_herm(d,g)
        x=g.normal(size=d);x-=x.mean()
        return np.diag(x/np.linalg.norm(x)*np.sqrt(d))
    m=int(np.prod(ds))
    H=np.zeros((m,m),complex)
    for i,d in enumerate(ds):
        H+=.6*embed({i:draw(d)},ds)
    for i,j in edges:
        H+=g.uniform(.8,1.25)*embed({i:draw(ds[i]),j:draw(ds[j])},ds)
    H=array(H)
    if commuting:
        return H.diagonal().real*(1.36/H.diagonal().abs().max())
    w,v=t.linalg.eigh(H)
    w*=1.36/w.abs().max()
    return (v*t.exp(-1j*w))@v.mH,(v*w)@v.mH
def sources(ds,g):
    # Reference one is a correlated diagonal mixture with irregular level assignments.
    D=int(np.prod(ds))
    p=array(g.permutation(np.linspace(.30,1.70,D))/D)
    # The negative logarithm of the second contains an arbitrary diagonal
    # landscape and simultaneous single-coordinate transitions. Both densities are mixed.
    h=np.diag(g.uniform(-.45,.45,D)).astype(complex)
    for i,d in enumerate(ds):
        mag=g.uniform(.14,.21,(d,d))
        a=np.triu(mag*np.exp(2j*np.pi*g.random((d,d))),1)
        h+=embed({i:a+a.conj().T},ds)
    lam,v=t.linalg.eigh(array(h))
    q=(v*t.softmax(-lam,0))@v.mH
    return p,q
def rr(seed):
    t.manual_seed(seed)
    return np.random.default_rng(seed)
def generate(seed,dimensions):
    g=rr(seed)
    dupe=[i for i,d in enumerate(dimensions) if d>2 and dimensions.count(d)>1]
    c=g.choice(dupe)
    ds=[dimensions[c]]+[dimensions[i] for i in g.permutation(len(dimensions)) if i!=c]
    T=ds[0]; D=int(np.prod(ds));M=D//T
    edges=pairs(len(ds)-1,g)
    U,H=interaction(ds[1:],edges,g)
    w=haar(D)
    clock=haar(T)
    # The clock basis is independently Haar-rotated relative to the two additional states.
    p,q=sources(ds,g)
    a=(w*p)@w.mH
    b=w@q@w.mH
    train=(D+2)//3+24
    ini=norm(t.randn((M,train+8),device='cuda',dtype=C))
    seq=[ini]
    for _ in range(T-1):seq.append(U@seq[-1])
    # Physical output in a single D-dimensional vector space.
    x=(clock@t.stack(seq).reshape(T,-1)).reshape(D,-1)/np.sqrt(T)
    y=w@x
    return dict(first=a,second=b,states=y[:,:train].contiguous()),dict(frame=w,dims=ds,edges=edges,H=H,basis=clock,test=y[:,train:].contiguous())
