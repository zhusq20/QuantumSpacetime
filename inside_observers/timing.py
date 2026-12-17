"""Can a fixed memory-write event be localized in both internal clocks?
Test each candidate separately on identical copies, never jointly measure incompatible clocks."""
from pathlib import Path
import torch as t
import numpy as np
from scipy.optimize import linear_sum_assignment
import time,sys,csv
from worlds import build,jobs
from upstream.guard import start,ready

def one(task):
    world=build(task)
    T=world['dims'][0];M=world['powers'].shape[-1]
    L=world['change'].reshape(T,M,T,M)
    p=L.abs().square().sum((1,3)).cpu().numpy()/M
    # A fresh state at each recorded tick. Test the change of clock on the
    # entire matter subspace, not just the populations of a maximally mixed state.
    blocks=L.permute(0,2,1,3)
    s2=blocks.mH@blocks
    eye=t.eye(M,device='cuda',dtype=L.dtype)
    err=float((s2-t.as_tensor(p,device='cuda')[:,:,None,None]*eye).abs().max())
    iy,ix=linear_sum_assignment(-p)
    meta=world['meta']
    return dict(case=meta['case'],T=T,peak_after_A=p[:,-1].max(),peak_after_B=p[-1,:].max(),
        align=p.trace()/T,reverse=p[:,::-1].trace()/T,best_permutation=p[iy,ix].mean(),
        input_check=err,stochastic_err=abs(p.sum(0)-1).max()),p
def main(rank):
    start(rank)
    dest=Path('results/timing');dest.mkdir(exist_ok=True)
    st=time.monotonic()
    tab={}
    with open(dest/f'{rank}.csv','w') as f:
        for i,task in enumerate(list(jobs())[rank::8]):
            if i%16==0:ready()
            r,p=one(task)
            assert r['input_check']<1.e-10 and r['stochastic_err']<1e-10
            if i==0:w=csv.DictWriter(f,fieldnames=list(r));w.writeheader()
            w.writerow(r)
            tab[r['case']]=p
            if i%16==0 or i==147:print(i,r['case'],r['input_check'],time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
    np.savez(dest/f'{rank}.npz',**tab)
if __name__=='__main__':main(int(sys.argv[1]))
