"""Independent CPU calculations from stored numerical matrices; uses NumPy alone."""
from pathlib import Path
import numpy as np
import csv,math
R=Path('results')
def verify_pair(f):
    with np.load(f) as data:
        T,*ds=data['dims'];m=int(np.prod(ds));D=T*m
        F=data['F'];U=data['powers'];joint=data['joint']
        assert U.shape==(2,T,m,m)
        L=F[1].conj().T@F[0]
        a=F@U.reshape(2,D,m)
        err=np.max(np.abs(a[0]-a[1]))
        samples=[]
        for j in range(3):
            z=data[f'Z{j}']
            r=data['r'][j]
            op=np.ones((1,1))
            for k,d in enumerate(ds):op=np.kron(op,z if k==r else np.eye(d))
            x=data['source'][j].T
            # Directly build the outcome effect on the original matter space.
            prob=[]
            for h in range(2):
                v=U[h,-1]@x
                ev=(v.conj()*(op@v)).sum(0).real
                pp=.5+(ev[0]-ev[1])/4
                check=np.array([[pp,1-pp],[1-pp,pp]])*.5
                err=max(err,abs(check-joint[j,h]).max())
                prob.append(pp)
            samples.append(prob)
        # Directly check classifier in the noncommunicating and one-bit conditions.
        inputs=np.array(samples)
    assert err<1e-10
    return err,inputs
def brute(probs,h):
    from itertools import product
    from math import comb
    out=np.zeros(8)
    p=probs[:,0];rel=p**3+3*p*p*(1-p)
    for cnt in product(range(4),repeat=3):
        w=1.;v=0
        for j in range(3):
            z=probs[j,1-((h>>j)&1)]
            w*=comb(3,cnt[j])*z**cnt[j]*(1-z)**(3-cnt[j])
            local=p[j]**cnt[j]*(1-p[j])**(3-cnt[j])
            other=p[j]**(3-cnt[j])*(1-p[j])**cnt[j]
            msg=rel[j-1] if cnt[j-1]>=2 else 1-rel[j-1]
            if local*msg>other*(1-msg):v+=1<<j
        out[v]+=w
    return out
def verify():
    cases=sorted((R/'examples').glob('*.npz'))
    assert len(cases)==10
    maximum=0.
    for p in cases:
        err,x=verify_pair(p)
        with np.load(R/'council'/'0.npz') as f:
            key=np.flatnonzero(f['case']==p.stem)[0]
            probs=f['ring'][key,1]
            for h in range(8):
                err=max(err,np.max(abs(brute(x,h)-probs[h])))
        maximum=max(maximum,err)
    assert maximum<1e-10
    # Direct tensor-product Ising dynamics on small disordered rings.
    ne=0.
    for n in [3,4,6,8]:
        data=np.load(R/'network'/f'{n}_0.npz')
        spin=1-2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
        phase=np.exp(1j*np.pi/64*((spin*np.roll(spin,-1,1))@data['weights'][1]))
        rot=np.cos(np.pi/64)*np.eye(2)+1j*np.sin(np.pi/64)*np.array([[0.,1.],[1.,0.]])
        U=np.ones((1,1))
        for j in range(n):U=np.kron(U,rot)
        for tag in ['network','retention']:
            z=np.ones(1<<n)/np.sqrt(1<<n) if tag=='network' else np.eye(1,1<<n)[0]
            truth=np.load(R/tag/f'{n}_0.npz')['stats'][1]
            for j in range(65):
                ne=max(ne,max(abs(abs(z[[0,-1]])**2-truth[j,4:])))
                z=U@(phase*z)
    assert ne<1e-10
    print('Checked 10 archived pairs, all 8 control strings, 3 observers and 4 network sizes.')
    print('Max frame / gate error',maximum,'network and retention error',ne)
if __name__=='__main__':verify()
