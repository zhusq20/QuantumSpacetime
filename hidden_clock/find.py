"""Classical, blind clock selection. No simulator or label data."""
import numpy as np

def select(obs,shots=None):
    cov=np.einsum('sni,snj->nij',obs,obs)/len(obs)
    w,v=np.linalg.eigh(cov)
    axis=v[:,:,0]
    values=np.linalg.norm(np.einsum('sni,ni->sn',obs,axis),axis=0)/np.sqrt(len(obs))
    cutoff=1e-9 if shots is None else 1.3/np.sqrt(shots)
    return np.flatnonzero(values<cutoff),axis,values,w

def match(obs):
    # unknown local frames. Identify pairs with a shared conserved component.
    b,m,n,_=obs.shape
    x=obs.transpose(2,1,3,0).reshape(n,m*3,b)
    G=(x@x.transpose(0,2,1)/b).reshape(n,m,3,m,3)
    p,q=np.triu_indices(m,1)
    def block(i,j):
        return G[:,i,:,j,:]  # advanced pair is first axis
    D=np.concatenate((np.concatenate((block(p,p),-block(p,q)),axis=-1),
                     np.concatenate((-block(q,p),block(q,q)),axis=-1)),axis=-2)
    val=np.linalg.eigvalsh(D)
    cost=(val[:,:,0]/np.maximum(val.sum(-1),1e-15)).mean(1)
    # Join paths via their endpoints, avoiding loops.
    paths=[[i] for i in range(m)]
    for idx in np.argsort(cost):
        i,j=p[idx],q[idx]
        a=next((a for a in paths if i==a[0] or i==a[-1]),None)
        c=next((a for a in paths if j==a[0] or j==a[-1]),None)
        if a is None or c is None or a is c:continue
        paths.remove(a);paths.remove(c)
        paths.append((a if a[-1]==i else a[::-1])+(c if c[0]==j else c[::-1]))
        if len(paths)==1:break
    r=np.asarray(paths[0])
    purity=np.mean((obs**2).sum(-1),axis=(0,2))
    if purity[r[0]]<purity[r[-1]]:r=r[::-1]
    return r,cost

def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-20)

def estimate(obs,r):
    b,m,n,_=obs.shape
    x=np.concatenate((obs[:,r[:-1]],-obs[:,r[1:]]),axis=-1).reshape(-1,n,6).transpose(1,0,2)
    _,V=np.linalg.eigh(x.transpose(0,2,1)@x)
    u=norm(V[:,:3,0]);v=norm(V[:,3:,0])
    beta=.5*np.median(np.arccos(np.clip((u*v).sum(-1),-1,1)))
    xx=norm(np.cross(u,v))
    F=np.stack([xx,np.cross(u,xx),u],axis=-1)
    X,Y,Z=np.einsum('sni,nij->jsn',obs[:,r[0]],F)
    A,B,C=np.einsum('sni,nij->jsn',obs[:,r[1]],F)
    Q=A+1j*(np.cos(2*beta)*B+np.sin(2*beta)*C)
    U=X+1j*Y
    target=.5*np.angle(Q*U.conj())
    weights=np.clip(np.minimum(abs(U),abs(Q))**2,.002,1)
    design=np.c_[np.ones(b),Z]
    proj=design.T[None]*weights.T[:,None,:]
    solve=np.linalg.solve(proj@design+1e-8*np.eye(n+1)[None],proj)
    delta=0.
    for i in range(6):
        a=np.einsum('nks,sn->kn',solve,target-delta)
        h=a[0]
        J=np.clip(a[1:],-.25,.25)
        J=.5*(J+J.T);np.fill_diagonal(J,0.)
        if i>=1:J[abs(J)<.0315]=0.
        delta=.5*np.arctan(Z[:,:,None]*np.tan(2*J)[None]).sum(1)-Z@J
    return beta,F,J,h

def fit(obs):
    r,_=match(obs)
    return (r,)+estimate(obs,r)
