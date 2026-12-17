"""An autonomous stationary model. Exact complementary clock energy for each basis string."""
from pathlib import Path
import time,sys
import numpy as np
import torch as t
from state import graph
from rotor_infer import unit,phase,infer,predict_new
D=2048
N=30
REPS=64
BATCH=8
COUNT=512
def data(k):
    seed=62031000+k
    g=np.random.default_rng(seed)
    kind=(k+k//8)%2
    i,j=np.nonzero(np.triu(graph(N,kind,g),1))
    A=np.zeros((N,N))
    A[i,j]=g.choice([-1,1],len(i))*g.integers(2,8,len(i))
    A+=A.T.copy()
    assert np.gcd.reduce(abs(A.astype(int).ravel()))==1
    labels=g.choice(D,size=32,replace=False)
    S=g.integers(0,2,(REPS,N)).astype(float)
    U=g.integers(0,2,(8,N)).astype(float)
    return A,labels,S,U
def signals(S,A,theta):
    # For each probe i fix all other n_j according to S, put i in |+>.
    f=S@A
    return unit(f[:,None]*theta[:,:,None,None])
def noisy(z,m):
    def draw(x):
        return t.binomial(t.full_like(x,m),(.5+.5*x).clamp(0,1))*(2./m)-1
    return t.complex(draw(z.real),draw(z.imag))
def angular(x):
    return phase(unit(x))
def score(J,a,q,A,theta,theta_new):
    # Global reflection is the only alignment allowed, shared by graph and both sets.
    plus=angular(a-theta).square().mean(1)
    minus=angular(a+theta).square().mean(1)
    sign=t.where(plus<=minus,1.,-1.)[:,None]
    angle=angular(sign*a-theta).square().mean(1).sqrt()
    test=angular(sign*q-theta_new).square().mean(1).sqrt()
    Jc=sign[:,:,None]*J
    present=(J!=0); actual=A!=0
    graph_ok=(present==actual).all((1,2))
    exact=(Jc==A).all((1,2))
    f1=2*(present&actual).sum((1,2))/(present.sum((1,2))+actual.sum((1,2)))
    # Absolute interval errors, for all 276 pairs within a circle.
    i,j=t.triu_indices(a.shape[1],a.shape[1],offset=1)
    errs=(angular(a[:,i]-a[:,j]).abs()-angular(theta[:,i]-theta[:,j]).abs()).abs()
    return t.stack([graph_ok,exact,f1,angle,test,errs.mean(1),errs.amax(1),sign[:,0]],1)

def trial(rank,chunk):
    ids=np.arange(BATCH)+(chunk*8+rank)*BATCH
    t.manual_seed(420000+int(ids[0]))
    A,labels,S,U=[t.as_tensor(np.stack(z),device='cuda') for z in zip(*(data(k) for k in ids))]
    times=labels*(2*np.pi/D)
    theta=times[:,:24]; new=times[:,24:]
    v=signals(S,A,theta)
    test=signals(U,A,new)
    out={}
    for m in (1000,100,10):
        z=noisy(v,m); zz=noisy(test,m)
        a,J=infer(z,S)
        q=predict_new(zz,U,J)
        out[f'score{m}']=score(J,a,q,A,theta,new).cpu().numpy()
        if m==1000:
            out.update(J=J.cpu().numpy(),t=a.cpu().numpy(),new=q.cpu().numpy())
            lost=z.clone()
            # Destroy cross-channel synchronization, preserving each channel's multiset.
            ix=t.rand(z.shape,device='cuda').argsort(1)
            aa,JJ=infer(lost.gather(1,ix),S)
            qq=predict_new(zz,U,JJ)
            out['scrambled']=score(JJ,aa,qq,A,theta,new).cpu().numpy()
            # Same shots per setting with a small number of clock outcomes.
            for length in [4,8,12]:
                aa,JJ=infer(z[:,:length],S)
                qq=predict_new(zz,U,JJ)
                out[f'K{length}']=score(JJ,aa,qq,A,theta[:,:length],new).cpu().numpy()
            # Matched even-frequency control. True clock period is still 2pi.
            ve=signals(S,A*2,theta)
            ze=noisy(ve,m)
            aa,JJ=infer(ze,S)
            qq=predict_new(noisy(signals(U,A*2,new),m),U,JJ)
            out['even_true']=score(JJ,aa,qq,2*A,theta,new).cpu().numpy()
            out['even_folded']=score(JJ,aa,qq,A,2*theta,2*new).cpu().numpy()
            # An extra internal spin has unit gap. Use its two quadratures
            # to orient and lift the doubled angle, without seeing clock labels.
            hand=noisy(unit(times),m)
            full=t.cat((aa,qq),1)
            side=((hand[:,:24].square()*unit(-aa)).real.mean(1)>
                  (hand[:,:24].square()*unit(aa)).real.mean(1))
            direction=t.where(side,1.,-1.)[:,None]
            root=.5*angular(full*direction)
            change=(hand*unit(-root)).real<0
            lifted=angular(root+np.pi*change)
            out['lifted']=score(2*JJ*direction[:,:,None],lifted[:,:24],lifted[:,24:],2*A,theta,new).cpu().numpy()
            out['hand_errors']=t.stack([angular(phase(hand)-times).square().mean(1).sqrt(),
                                       angular(lifted-times).abs().amax(1)],1).cpu().numpy()
            out['even_identity']=(ve-signals(S,A,2*theta)).abs().amax((1,2,3)).cpu().numpy()
    return dict(ids=ids,A=A.cpu().numpy(),labels=labels.cpu().numpy(),**out)

def main(rank,smoke):
    t.cuda.set_device(rank)
    t.set_default_dtype(t.float64)
    path=Path('results/rotor')
    path.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for chunk in range(COUNT//BATCH//8):
        target=path/f'{rank}_{chunk}.npz'
        if target.exists() and not smoke: continue
        d=trial(rank,chunk)
        if smoke:
            for k,v in d.items():
                if k.startswith(('score','K','even_','scrambled')): print(k,np.round(v.mean(0),5))
            return
        tmp=target.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**d)
        tmp.replace(target)
        print(chunk,time.monotonic()-start,np.round(d['score1000'].mean(0),6),flush=True)
if __name__=='__main__': main(int(sys.argv[1]),'--test' in sys.argv)
