"""Held-out quantum-state test and blind detection of the winding number."""
from pathlib import Path
import time,sys,ctypes
import numpy as np
import torch as t
lib=ctypes.CDLL(str(Path(__file__).resolve().with_name('energy.so')))
lib.sector.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*2

def histogram(A,p):
    i,j=np.nonzero(np.triu(A,1))
    assert np.abs(A[i,j]).sum()<512 and p.numel()==1<<len(A)
    m=t.as_tensor((1<<i)|(1<<j),device='cuda',dtype=t.int32)
    w=t.as_tensor(A[i,j],device='cuda',dtype=t.int32)
    out=t.zeros(1024,dtype=t.float64,device='cuda')
    assert lib.sector(out.data_ptr(),p.data_ptr(),m.data_ptr(),w.data_ptr(),len(i),len(A))==0
    return out

def check():
    r=np.random.default_rng(341)
    a=r.integers(-3,4,size=(12,12))
    a=np.triu(a,1);a+=a.T.copy()
    p=r.random(4096);p/=p.sum()
    z=(np.arange(4096)[:,None]>>np.arange(12))&1
    E=((z@a)*z).sum(1)//2
    h=histogram(a,t.as_tensor(p,device='cuda')).cpu().numpy()
    assert abs(h-np.bincount(E+512,weights=p,minlength=1024)).max()<1e-13

def run(rank):
    t.cuda.set_device(rank)
    check()
    path=Path('results/haar')
    path.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for chunk in range(8):
        name=f'{rank}_{chunk}.npz'
        target=path/name
        if target.exists(): continue
        with np.load(Path('results/rotor')/name) as z: d=dict(z)
        A=d['A']
        # Check exact recovery up to orientation; only then can one energy index
        # be used for the true and predicted evolutions.
        sign=d['score1000'][:,7]
        assert np.array_equal(A,d['J']*sign[:,None,None])
        theta=2*np.pi*d['labels'][:,24:]/2048
        q=d['new']*sign[:,None]
        H=[]
        for a,i in zip(A,d['ids']):
            t.manual_seed(7110000+int(i))
            # Absolute squares of a complex Haar state are normalized iid exponentials.
            p=t.empty(1<<30,dtype=t.float64,device='cuda').exponential_()
            p.div_(p.sum())
            H.append(histogram(a,p))
            del p
        H=t.stack(H).cpu().numpy()
        assert abs(H.sum(1)-1).max()<1e-10
        def fidelity(delta):
            return abs((H[:,None,:]*np.exp(1j*delta[:,:,None]*np.arange(-512,512))).sum(2))**2
        np.savez_compressed(target,ids=d['ids'],H=H,F=fidelity(theta-q),
                            swapped=fidelity(theta-np.roll(q,1,axis=1)),fixed=fidelity(theta))
        print(chunk,time.monotonic()-start,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
