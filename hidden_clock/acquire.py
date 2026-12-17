"""Two passes over anonymous states. The second reads axes chosen by the first."""
from pathlib import Path
import time,sys
import numpy as np
import torch as t
from source import create,chunks
from lab import singles,read,sample
from find import select
from test import test
CASES={30:8,26:32,22:128,18:256}
SHOTS=[1000,10000,100000,1000000]

def query(N,i):
    # Balanced, randomly mixed clock sizes within each group of eight.
    k=int(np.random.default_rng(881100+N*100+i//8).permutation([2,3,4,5]*2)[i%8])
    z=create(N,k,i)
    seed=42213000+N*10000+i
    rng=np.random.default_rng(seed)
    cache=[]; raw=[]
    for w in chunks(z):
        raw.append(singles(w))
        if N<=26:cache.append(w)
        del w
    data=np.concatenate(raw)
    out={'exact':data}
    for m in SHOTS:out[str(m)]=sample(data,m,rng)
    for name in ['exact','100000','10000']:
        ids,ax,_,_=select(out[name],None if name=='exact' else int(name))
        if len(ids)<1 or len(ids)>min(7,N-10):continue
        # Never look up the prepared set here. Wrong candidates get measured too.
        mass=[];x=[]
        for w in (cache if cache else chunks(z)):
            p,obs=read(w.clone() if cache else w,ids,ax)
            x.append(obs);mass.append(p)
            del w
        out['p'+name]=np.concatenate(mass)
        v=np.concatenate(x)
        out['obs'+name]=v if name=='exact' else sample(v,int(name),rng)
    out['seed']=seed
    return z,out

def run(rank):
    test(rank)
    for d in ['sealed','blind']: Path('results',d).mkdir(exist_ok=True)
    t.cuda.empty_cache();start=time.monotonic()
    for N,count in CASES.items():
        for i in range(rank,count,8):
            f=Path(f'results/blind/{N}_{i}.npz')
            if f.exists():continue
            z,out=query(N,i)
            np.savez_compressed(f'results/sealed/{N}_{i}.npz',**z)
            temp=f.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**out);temp.replace(f)
            print('N i time peakGiB',N,i,time.monotonic()-start,t.cuda.max_memory_allocated()/2**30,flush=True)
        t.cuda.empty_cache()
if __name__=='__main__':run(int(sys.argv[1]))
