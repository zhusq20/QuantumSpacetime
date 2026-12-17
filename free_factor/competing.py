"""Make two candidate decompositions fit all histories, then test two-body locality."""
import numpy as np
import torch as t
import time,sys,json
from pathlib import Path
from guard import start,ready
from prepare import haar,C,generate,interaction
from contest import mixed,blind
from infer import streams
from ops import reduced
from plans import cases
from judge import assess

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

def generic(tr):
    M=len(tr['H']);T=tr['dims'][0]
    a=haar(M)
    fw=(tr['frame'].reshape(-1,M)@a).reshape(T*M,T*M)
    return dict(frame=fw,H=a.mH@tr['H']@a,dims=tr['dims'],edges=[],basis=tr['basis'],test=tr['test'])

def comparison(states,tr,oth,seed):
    # Use a common pair of spectra for each factorization, identical to the competition protocol.
    rho,real=mixed(tr,seed,alternative=oth['frame'])
    rows=blind(rho,states)
    # Cross-pairs sometimes identify the same clock and a single merged matter site.
    # Keep those counts, but compare graphs only on the finest factorizations.
    finest=max([len(row[1]) for row in rows],default=0)
    coarse=sum(len(row[1])<finest for row in rows)
    res=dict(found=len(rows),coarse=coarse,coarse_clock=sum(r[-1] is not None and len(r[1])<finest for r in rows),
             valid=sum(r[-1] is not None and len(r[1])==finest for r in rows))
    rows=[row for row in rows if len(row[1])==finest]
    for pair,ds,F,r in rows:
        if r is None:continue
        name='a_' if pair==real else 'b_'
        score=assess(r,tr if pair==real else oth)
        for k in ['factor_score','pointer','multibody','graph','min_F','rev']:
            res[name+k]=score[k]
        res[name+'edges']=int(r['edges'].sum()//2)
    return res
def main(rank):
    start(rank)
    root=Path('results/competing');root.mkdir(exist_ok=True)
    z=time.monotonic()
    with (root/f'{rank}.jsonl').open('w') as f:
        for num,(g,i,d) in enumerate(cases()[rank::8]):
            if i>=32 or g>4:continue
            ready()
            seed=9518012+1000*g+i
            x,tr=generate(seed,d)
            for label,other in [('matter',generic(tr)),('local',alternate(tr,np.random.default_rng(seed+84000)))]:
                result=comparison(x['states'],tr,other,seed)
                result.update(arm=label,seed=seed,case=f'{g}_{i:03}',D=len(x['states']),T=tr['dims'][0])
                f.write(json.dumps(result)+'\n')
                print(g,i,label,result['valid'],result.get('b_multibody'),result.get('b_min_F'),time.monotonic()-z,t.cuda.max_memory_allocated()/2**20,flush=True)
            f.flush()
if __name__=='__main__':main(int(sys.argv[1]))
