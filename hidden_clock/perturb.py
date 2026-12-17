"""Add one preparation to the same state family and repeat the blind search."""
import numpy as np
import torch as t
from pathlib import Path
from double import ensemble,forecast
from engine import permute
from alternatives import candidates
import time,sys

def probe(n,i):
    (u,v,w),z=ensemble(n,i)
    del v
    # A coherent kick on b and a core site independent of a. The three bits
    # contribute with binary weights. No populations are changed.
    q=(z['attach']+1)%n
    m=((t.arange(1<<n,device='cuda')>>q)&1).double()
    phase=m[None,:]*(np.pi/7)*t.arange(8,device='cuda')[:,None]
    p=permute(w,np.argsort(z['perm']))
    p.view(8,8,-1).mul_(t.polar(t.ones_like(phase),phase))
    del w
    x=permute(p,z['perm'])
    del p
    top,scores,counts,_=candidates(u,x)
    ids=np.flatnonzero(z['perm']>=n+3)
    singleton=len(top)==1 and np.array_equal(top[0][0],ids)
    out=dict(screen=scores,counts=counts,top=len(top),A_only=singleton,site=q)
    with np.load('results/double/'+str(n)+'_'+str(i)+'.npz') as d:
        assert np.array_equal(z['perm'],d['perm'])
        for j in range(int(d['n_top'])):
            get=lambda key:d[str(j)+'_'+key]
            out['f'+str(int(get('which')))]=forecast(x,*map(get,['ids','route','J','h']))
    return out

def main(rank):
    t.cuda.set_device(rank)
    root=Path('results/perturb')
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    for n,count in [(16,128),(20,128),(24,16)]:
        for i in range(rank,count,8):
            d=probe(n,i)
            np.savez(root/f'{n}_{i}.npz',**d)
            if i//8%4==0:print(n,i,d['A_only'],d['counts'],d['f0'][-1],d['f1'][-1],time.monotonic()-start,flush=True)
        t.cuda.empty_cache()
if __name__=='__main__':main(int(sys.argv[1]))
