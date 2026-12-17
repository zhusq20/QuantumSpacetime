"""An independent, unbiased coordination experiment. No branch or hidden interface in this model."""
from pathlib import Path
import ctypes as ct
import sys,time
import torch as t
import numpy as np
from upstream.guard import start,ready
C=t.complex128
P,I,F=ct.c_void_p,ct.c_int,ct.c_double
lib=ct.CDLL(str(Path(__file__).with_name('libnetwork.so').resolve()))
lib.track.argtypes=[P]*4+[I]*3+[F,P]
SIZES=[3,4,6,8,10,12,16,20,22,24]
STEPS=64
theta=np.pi/STEPS
def fast(n,weights,steps=STEPS,angle=theta,field=1.,unanimous=False):
    batch=len(weights)
    bits=np.array([(1<<i)|(1<<((i+1)%n)) for i in range(n)],np.int32)
    masks=t.as_tensor(np.tile(bits,(batch,1)),device='cuda')
    w=t.as_tensor(-angle*weights,dtype=t.float64,device='cuda').contiguous()
    v=t.full((batch,1<<n),2**(-n/2),device='cuda',dtype=C)
    if unanimous:v.zero_();v[:,0]=1.
    phase=t.empty_like(v)
    out=t.zeros(steps+1,batch,6,device='cuda',dtype=t.float64)
    assert t.cuda.current_stream()==t.cuda.default_stream()
    code=lib.track(v.data_ptr(),phase.data_ptr(),masks.data_ptr(),w.data_ptr(),n,batch,steps,-angle*field,out.data_ptr())
    if code:raise RuntimeError(code)
    return out.transpose(0,1).cpu().numpy(),v
def simple(n,weights,steps=STEPS,angle=theta,field=1.,unanimous=False):
    b=len(weights)
    v=t.full((b,1<<n),2**(-n/2),device='cuda',dtype=C)
    if unanimous:v.zero_();v[:,0]=1.
    idx=t.arange(1<<n,device='cuda')
    spin=1-2*((idx[:,None]>>t.arange(n,device='cuda'))&1).double()
    cross=spin*spin.roll(1,1)
    e=t.as_tensor(weights,device='cuda',dtype=t.float64)@cross.roll(-1,1).T
    ph=t.exp(1j*angle*e)
    metric=t.stack([t.ones_like(spin[:,0]),(1+cross.mean(1))/2,
         (1+(spin*spin.roll(n//2,1)).mean(1))/2,(1-spin.mean(1))/2,idx==0,idx==len(idx)-1],1)
    out=[v.abs().square()@metric]
    for _ in range(steps):
        v=v*ph
        for j in range(n):
            v=v*np.cos(field*angle)+1j*np.sin(field*angle)*v[:,idx^(1<<j)]
        out.append(v.abs().square()@metric)
    return t.stack(out,1).cpu().numpy(),v

def check(rank):
    n=12;w=np.random.default_rng(rank+882).uniform(.75,1.25,(3,n))
    x,u=fast(n,w,steps=11)
    y,v=simple(n,w,steps=11)
    err=float((u-v).abs().max())
    dif=float(abs(x-y).max())
    print('independent CUDA validation',err,dif,flush=True)
    assert err<1e-12 and dif<1e-10

def run(rank):
    start(rank)
    root=Path('results/network');root.mkdir(exist_ok=True)
    st=time.monotonic()
    check(rank)
    for n in SIZES:
        ready()
        count=128 if n<=20 else (64 if n==22 else 32)
        ids=np.arange(rank,count,8)
        if rank==0:ids=np.r_[-1,ids]
        rng=lambda k:np.random.default_rng(918100+n*1000+k)
        w=np.stack([rng(k).uniform(.75,1.25,n) if k>=0 else np.ones(n) for k in ids])
        size=min(len(ids),2**(25-n))
        fn=fast if n>=10 else simple
        y=np.concatenate([fn(n,w[i:i+size])[0] for i in range(0,len(ids),size)])
        assert abs(y[:,:,0]-1).max()<1.e-9 and abs(y[:,:,3]-.5).max()<1.e-9
        assert abs(y[:,:,4]-y[:,:,5]).max()<1.e-11
        np.savez(root/f'{n}_{rank}',ids=ids,weights=w,stats=y)
        print(n,len(ids),float(y[:,:,4:].sum(-1).mean()),time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
