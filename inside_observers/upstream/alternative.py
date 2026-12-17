import torch as t
from .prepare import C,haar,interaction

def alternate(tr,g):
    # On the common history code: W C diag(U^j) Q diag(B^{-j}) C2^*
    # change the clock, displace every conditional matter subsystem.
    ds=tr['dims'];T=ds[0];D=len(tr['frame']);M=D//T;n=len(ds)-1
    w,a=t.linalg.eigh(tr['H'])
    u=(a*t.exp(-1j*w))@a.mH
    second=[(0,i) for i in range(1,n)]
    if len(tr['edges'])==len(second):second.append((1,n-1))
    b,h=interaction(ds[1:],second,g)
    v=tr['frame'].reshape(D,T,M)
    v=(tr['basis'].T@v.permute(1,0,2).reshape(T,-1)).reshape(T,D,M)
    aa=t.eye(M,device='cuda',dtype=C)
    bb=aa
    X=[];Y=[]
    for _ in range(T):
        X.append(aa);Y.append(bb);aa=u@aa;bb=b@bb
    f=t.fft.fft(t.eye(T,dtype=C,device='cuda'),norm='ortho')
    q=t.eye(T,dtype=C,device='cuda');q[1:,1:]=haar(T-1)
    q=f@q@f.mH
    v=(q.T@(v@t.stack(X)).reshape(T,-1)).reshape(T,D,M)@t.stack(Y).mH
    c2=haar(T)
    fw=(c2.conj()@v.reshape(T,-1)).reshape(T,D,M).permute(1,0,2).reshape(D,D)
    return dict(frame=fw,H=h,dims=ds,edges=second,basis=c2,test=tr['test'])

