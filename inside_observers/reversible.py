"""Check the compressed probability calculation against a full reversible 21-logical-qubit circuit.
Keep all 8 selector strings, three 3-bit records, 3 vote flags, 3 link flips, 3 outputs.
The parity branches stand for orthogonal joint memory-environment states. No phase interference
is discarded by the controlled gates used here. Runs one system at a time."""
from pathlib import Path
from upstream.guard import start
import torch as t
import numpy as np
import time,sys

def simulate(p,q):
    # Positions in a single register: yyy vvv eee rrrrrrrrr hhh (little endian).
    dev=p.device
    C=t.complex128
    pos=t.arange(1<<15,device=dev)
    H=pos&7
    record=(pos>>3)&511
    err=pos>>12
    amp=t.full(pos.shape,8**-.5,dtype=C,device=dev)
    ints=t.arange(3,device=dev)
    count=t.stack([((record[:,None]>>(j*3+ints))&1).sum(1) for j in range(3)],1)
    private=(count>=2).long()
    bit=((H[:,None]>>ints)&1)
    pp=t.where(bit.bool(),p,1-p)
    av=(pp**count*(1-pp)**(3-count)).prod(1)
    flips=(err[:,None]>>ints)&1
    amp*=t.sqrt(av*(t.where(flips.bool(),t.full_like(pp,q),t.full_like(pp,1-q))).prod(1))
    vote=(private*(1<<ints)).sum(1)
    incoming=private.roll(1,1)^flips
    rel=(p**3+3*p*p*(1-p)).roll(1)
    strength=q+(1-2*q)*rel
    ll=(2*count-3)*t.logit(p)+(2*incoming-1)*t.logit(strength)
    choice=t.where(ll.abs()<=1e-12,private.bool(),ll>0)
    decision=(choice*(1<<ints)).sum(1)
    # Isometric action on states with clean ancillary votes and outputs.
    target=pos^(vote<<15)^(decision<<18)
    state=t.zeros(1<<21,dtype=C,device=dev)
    state.scatter_(0,target,amp)
    weights=state.reshape(8,8,4096,8).abs().square().sum(2)
    # Compare conditionally on each of the eight control branches.
    return weights.sum(1).T*8,weights.sum(0).T*8

def main(rank):
    start(rank)
    root=Path('results/circuit');root.mkdir(exist_ok=True)
    with np.load(f'results/survey/{rank}.npz') as d,np.load(f'results/council/{rank}.npz') as z:
        prob=d['joint'][:,:,0,0,0]+d['joint'][:,:,0,1,1]
        cases=d['case']
        assert z['rounds'][1]==3
        ref=[z[k][:,1] for k in ('solo','ring','q10')]
    delta=[]
    st=time.monotonic()
    for i,row in enumerate(prob):
        p=t.as_tensor(row,device='cuda')
        a,solo=simulate(p,0.)
        b,_=simulate(p,.1)
        delta.append([np.max(abs(x.cpu().numpy()-y[i])) for x,y in zip([solo,a,b],ref)])
        if i%16==0 or i==len(cases)-1:print(i,max(delta[-1]),time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
    np.savez(root/f'{rank}.npz',case=cases,diff=np.array(delta))
    assert np.max(delta)<1e-10
if __name__=='__main__':main(int(sys.argv[1]))
