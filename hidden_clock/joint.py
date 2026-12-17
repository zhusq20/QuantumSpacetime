"""Repeat the blind measurements, now calibrating axes by two-site tomography."""
from pathlib import Path
import numpy as np,torch as t
import sys,time
from engine import permute
from source import chunks
from lab import read,sample
from find import select
from pairfit import refine
from acquire import CASES

def density(w,ids):
    n=w.shape[1].bit_length()-1
    u=permute(w,np.r_[np.setdiff1d(np.arange(n),ids),ids]).view(len(w),1<<len(ids),-1)
    return (u@u.mH).cpu().numpy()

def compute(N,k):
    key=f'{N}_{k}.npz'
    with np.load('results/blind/'+key) as p:
        raw={s:p[s] for s in ['exact','100000','10000']}
    with np.load('results/sealed/'+key) as p: z=dict(p)
    ids={s:select(a,None if s=='exact' else int(s))[0] for s,a in raw.items()}
    ids={s:q for s,q in ids.items() if 1<=len(q)<=min(7,N-10)}
    masks=set(tuple(v) for v in ids.values())
    pieces={q:[] for q in masks}
    cache=[]
    for w in chunks(z):
        if N<=26:cache.append(w)
        for q in masks: pieces[q].append(density(w,np.array(q)))
        del w
    rhos={q:np.concatenate(v) for q,v in pieces.items()}
    d={}
    for s,idx in ids.items():
        rho=rhos[tuple(idx)]
        m=None if s=='exact' else int(s)
        rng=np.random.default_rng(3817000+N*10000+k+(m or 0))
        chosen,ax,gap=refine(raw[s],rho,m,rng)
        d['axes'+s]=ax
        d['gap'+s]=gap
        if not m:d['rho']=rho
        obs=[];mass=[]
        for w in (cache if cache else chunks(z)):
            p,y=read(w.clone() if cache else w,chosen,ax)
            mass.append(p);obs.append(y)
            del w
        obs=np.concatenate(obs)
        d['p'+s]=np.concatenate(mass)
        d['obs'+s]=obs if not m else sample(obs,m,rng)
    return d
def main(rank):
    t.cuda.set_device(rank)
    root=Path('results/joint')
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    for N,count in reversed(list(CASES.items())):
        for k in range(rank,count,8):
            path=root/f'{N}_{k}.npz'
            if path.exists():continue
            d=compute(N,k)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**d);tmp.replace(path)
            print(N,k,time.monotonic()-start,t.cuda.max_memory_allocated()/2**30,flush=True)
        t.cuda.empty_cache()
if __name__=='__main__':main(int(sys.argv[1]))
