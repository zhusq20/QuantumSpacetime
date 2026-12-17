"""Post-hoc numerical rank audit, with the planted frame revealed only here."""
from functools import reduce
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np

def rankcheck(p):
    with np.load(p) as f, np.load('results/sealed/'+p.name) as z:
        n=len(z['J'])
        ids=np.flatnonzero(z['order']>=n)
        T=1<<len(ids)
        V=reduce(np.kron,z['R'][ids[::-1]])
        code=sum(((np.arange(T)>>j)&1)<<(z['order'][site]-n) for j,site in enumerate(ids))
        r=np.argsort(z['tau'][code])
        x=V[:,r]
        b=(x.conj().T@f['rho']@x)*T
        e=max(abs(b[:,1:,1:]-b[:,:-1,:-1]).max(),abs(b.diagonal(axis1=1,axis2=2)-1).max())
        y=b[:,0,1:]
        F=np.c_[y.real,y.imag]
        d=np.linalg.svd(F-F.mean(0),compute_uv=False)
        # Matched negative control. Keep every conditional trajectory and
        # load a different pointer labelling in every preparation.
        N,idx=map(int,p.stem.split('_'))
        rng=np.random.default_rng(995000+N*1000+idx)
        neg=np.stack([m[np.ix_(q,q)] for m in b for q in [rng.permutation(T)]])
        def singular(a):
            g=a.reshape(len(a),-1)
            x=np.c_[g.real,g.imag]
            return np.linalg.svd(x-x.mean(0),compute_uv=False)
        p0=singular(b)
        p1=singular(neg)
        return dict(shared_next=p0[2*T-2],unsynced_next=p1[2*T-2],unsynced_rank=int((p1>1e-9).sum()),case=p.stem,k=len(ids),T=T,residual=e,smin=d[-1],smax=d[0],
                    rank=int((d>1e-9).sum()),needed=2*(T-1))
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:rows=list(pool.map(rankcheck,sorted(Path('results/joint').glob('*.npz'))))
    with open('results/rank.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in range(2,6):
        r=[a for a in rows if a['k']==k]
        print(k,len(r),sum(a['rank']==a['needed'] for a in r),max(a['residual'] for a in r),min(a['smin'] for a in r))
