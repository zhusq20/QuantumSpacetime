"""CUDA helpers. All time, angle and interaction units are dimensionless."""
import ctypes
from pathlib import Path
import torch as t
import numpy as np
lib=ctypes.CDLL(str(Path(__file__).resolve().with_name('kicks.so')))
lib.propagate.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_double]
lib.history.argtypes=lib.propagate.argtypes+[ctypes.c_void_p]

def graph(n,kind,rng):
    # ring with 1st/2nd neighbours or periodic rectangular grid
    cols={12:4,16:4,20:5,24:6,25:5,27:9,30:6}[n]
    i=np.arange(n)
    perm=rng.permutation(n)
    jj=np.zeros((n,n))
    for dst in ([(i+1)%n,(i+2)%n] if kind==0 else
                [(i+cols)%n,i//cols*cols+(i+1)%cols]):
        jj[perm,perm[dst]]=rng.choice([-1,1],n)*rng.uniform(.063,.153,n)
    jj+=jj.T.copy()
    assert ((jj!=0).sum(0)==4).all()
    return jj

def input_state(S):
    z=S/np.sqrt(2)
    b,n=z.shape
    u=t.as_tensor(np.stack((np.sqrt((1+z)/2),1j*np.sqrt((1-z)/2)),axis=-1),device='cuda')
    def part(indices):
        v=t.ones((b,1),device='cuda',dtype=t.complex128)
        for i in indices: v=(u[:,i,:,None]*v[:,None]).reshape(b,-1)
        return v
    return (part(range(n//2,n))[:,:,None]*part(range(n//2))[:,None,:]).reshape(b,-1)

def simulate(v,J,h,angle,length,history=False,keep=False):
    assert t.cuda.current_stream()==t.cuda.default_stream()
    assert v.is_contiguous() and v.dtype==t.complex128 and v.is_cuda
    n=len(h); b=len(v)
    assert v.shape==(b,1<<n)
    a,c=np.nonzero(np.triu(J,1))
    bits=np.r_[(1<<a)|(1<<c),1<<np.arange(n)].astype(np.int32)
    weight=np.r_[J[a,c],h].astype('float64')
    masks=t.as_tensor(np.tile(bits,(b,1)),device='cuda')
    weights=t.as_tensor(np.tile(weight,(b,1)),device='cuda')
    phase=t.empty_like(v)
    if history:
        w=t.empty(length,*v.shape,dtype=v.dtype,device='cuda')
        w[0].copy_(v)
        sig=t.zeros((length,b,n,4),dtype=t.float64,device='cuda')
    else: w=v.clone()
    args=(w.data_ptr(),phase.data_ptr(),masks.data_ptr(),weights.data_ptr(),
          len(bits),b,n,length,float(angle))
    status=lib.history(*args,sig.data_ptr()) if history else lib.propagate(*args)
    if status: raise RuntimeError(f'CUDA {status}')
    if not history: return w
    return (sig,w) if keep else sig

def exact_cpu(v,J,h,angle,length):
    n=len(h)
    bits=np.arange(1<<n)
    z=1-2*((bits[:,None]>>np.arange(n))&1)
    phase=np.exp(-1j*(.5*((z@J)*z).sum(1)+z@h))
    states=[v]
    for _ in range(length-1):
        v=v*phase
        for i in range(n): v=np.cos(angle)*v-1j*np.sin(angle)*v[bits^(1<<i)]
        states.append(v)
    return np.stack(states)

def check(rank):
    t.cuda.set_device(rank)
    rng=np.random.default_rng(482+rank)
    n=12
    j=graph(n,rank%2,rng)
    h=rng.uniform(-.02,.02,n)
    x=input_state(rng.choice([-1.,1.],size=(2,n)))
    a=.37
    s,w=simulate(x,j,h,a,32,True,True)
    s,w=s.cpu().numpy(),w.cpu().numpy()
    ref=np.stack([exact_cpu(v,j,h,a,32) for v in x.cpu().numpy()],1)
    def err(a,b): return np.max(np.abs(a-b))
    errors=[err(ref,w),err(s[:,:,:,3],1.)]
    for k in range(n):
        v=ref.reshape(32,2,-1,2,1<<k)
        u,d=v[:,:,:,0],v[:,:,:,1]
        c=2*(u.conj()*d).sum((-1,-2))
        z=(abs(u)**2-abs(d)**2).sum((-1,-2))
        errors.append(err(np.stack([c.real,c.imag,z],-1),s[:,:,k,:3]))
    errors.append(err(s[:-1,:,:,2],s[1:,:,:,2]*np.cos(2*a)-s[1:,:,:,1]*np.sin(2*a)))
    assert max(errors)<2e-12,errors
    print('CPU amplitudes, conditional local observables, link identity max error',max(errors),flush=True)
