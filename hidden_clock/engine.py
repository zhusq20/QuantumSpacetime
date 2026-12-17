"""Full state vectors in a common anonymous tensor product. Qubit 0 is the low bit."""
from pathlib import Path
import ctypes as ct
import numpy as np
import torch as t
lib=ct.CDLL(str(Path(__file__).resolve().with_name('anonymous.so')))
P,I,F=ct.c_void_p,ct.c_int,ct.c_double
lib.history.argtypes=[P]*4+[I]*4+[F,P]
lib.propagate.argtypes=[P]*4+[I]*4+[F]
lib.moments.argtypes=[P,P,I,I]
lib.basis.argtypes=[P,P,I,I,I]
lib.reorder.argtypes=[P]*5+[I,I,I]

def cuda(code):
    if code: raise RuntimeError(f'CUDA code {code}')
def gpu(x):
    return t.as_tensor(np.ascontiguousarray(x),device='cuda')
def shape(v):
    assert t.cuda.current_stream()==t.cuda.default_stream()
    assert v.is_cuda and v.dtype==t.complex128 and v.is_contiguous() and v.ndim==2
    b,N=v.shape
    n=N.bit_length()-1
    assert N==1<<n and v.numel()<=2**31
    return n,b

def rotate(v,mat,ids=None):
    n,b=shape(v)
    if ids is None: ids=range(n)
    mask=sum(1<<int(i) for i in ids)
    A=gpu(np.asarray(mat,dtype=np.complex128))
    assert A.shape==(n,2,2)
    cuda(lib.basis(v.data_ptr(),A.data_ptr(),n,b,mask))
    return v

def permute(v,order,rank=None):
    # order[i] is the bit in the input addressed by output bit i.
    n=len(order)
    assert sorted(order)==list(range(n))
    if rank is not None:
        T,b,D=v.shape
        s=D.bit_length()-1
        assert T*D==1<<n and len(rank)==T
    else: _,b=shape(v);s=0;rank=[0]
    def table(axes):
        a=np.arange(1<<len(axes),dtype=np.int32)
        val=np.zeros_like(a)
        for i,j in enumerate(axes): val|=((a>>i)&1)<<int(j)
        return gpu(val)
    lo=table(order[:15]);hi=table(order[15:]);r=gpu(np.int32(rank))
    w=t.empty(b,1<<n,dtype=t.complex128,device='cuda')
    cuda(lib.reorder(v.data_ptr(),w.data_ptr(),lo.data_ptr(),hi.data_ptr(),r.data_ptr(),n,b,s))
    return w

def moments(v):
    n,b=shape(v)
    out=t.zeros((b,n,4),dtype=t.float64,device='cuda')
    cuda(lib.moments(v.data_ptr(),out.data_ptr(),n,b))
    return out

def product(spinors):
    b,n,_=spinors.shape
    u=gpu(spinors)
    def part(ids):
        v=t.ones((b,1),dtype=t.complex128,device='cuda')
        for j in ids:v=(u[:,j,:,None]*v[:,None]).reshape(b,-1)
        return v
    return (part(range(n//2,n))[:,:,None]*part(range(n//2))[:,None]).reshape(b,-1)

def evolve(v,J,h,beta,T,all_steps=False):
    n,b=shape(v)
    a,c=np.nonzero(np.triu(J,1))
    masks=np.r_[(1<<a)|(1<<c),1<<np.arange(n)].astype(np.int32)
    w=np.r_[J[a,c],h].astype(np.float64)
    m=gpu(np.tile(masks,(b,1)));u=gpu(np.tile(w,(b,1)))
    ph=t.empty_like(v)
    if all_steps:
        out=t.empty(T,b,1<<n,dtype=v.dtype,device='cuda')
        out[0].copy_(v)
    else:out=v.clone()
    args=(out.data_ptr(),ph.data_ptr(),m.data_ptr(),u.data_ptr(),len(w),b,n,T,float(beta))
    if all_steps: cuda(lib.history(*args,None))
    else: cuda(lib.propagate(*args))
    return out
