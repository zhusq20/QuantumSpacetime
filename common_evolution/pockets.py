"""A deterministic grid of distinct Fermi projectors. One process per GPU."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch as T

N=2**20
SIDE=1024
L=1024
def boundaries(ids):
    # Half-grid boundaries. Even indices on both sides exclude u+v=0.
    return 26214+204*(ids//SIDE), N//2-26214-204*(ids%SIDE)-2

def counts(p):
    # Sort the entire distribution. W_p is the first rank attaining p.
    c=T.sort(p,dim=-1,descending=True).values.cumsum(-1)
    targets=c.new_tensor([.5,.75,.9]).expand(len(p),3).contiguous()
    return T.searchsorted(c,targets).int()+1, (c[:,-1]-1).abs()

def setup(n,l):
    m=T.arange(n,device='cuda')
    m=T.minimum(m,n-m)
    return m,T.cos(m*(2*np.pi/n)),[1+.6*T.cos(((m*d)%n)*(2*np.pi/n)) for d in (8,l)]

def compute(setup_data, lo, hi, t):
    m,x,factors=setup_data
    n=x.numel()
    a,b=[T.as_tensor(z,device='cuda')[:,None] for z in (lo,hi)]
    u,v=[T.cos((z+.5)*(2*np.pi/n)) for z in (a,b)]
    occ=(m>a)&(m<=b)
    g=(x-u)*(x-v)
    fill=(2*(b-a))/n
    values=[]
    for factor in factors:
        e=g*factor
        bad=((e<0)!=occ).sum(1)+(e==0).sum(1)
        psi=T.fft.ifft(T.polar(occ.double(), -t*e))
        p=psi.abs().square_().div_(fill)
        w,err=counts(p)
        values.append(T.cat((w,err[:,None],bad[:,None]),dim=1))
        del e,psi,p
    return T.cat(values,dim=1)

def smoke():
    n=4096
    data=setup(n,64)
    a,b=np.array([120,425]),np.array([1204,1622])
    ans=compute(data,a,b,64).cpu().numpy()
    k=np.arange(n)*(2*np.pi/n)
    for i,(lo,hi) in enumerate(zip(a,b)):
        x=np.cos(k)
        u,v=np.cos((np.array([lo,hi])+.5)*(2*np.pi/n))
        g=(x-u)*(x-v)
        for j,d in enumerate([8,64]):
            e=g*(1+.6*np.cos(d*k))
            occ=e<0
            p=abs(np.fft.ifft(occ*np.exp(-64j*e)))**2/occ.mean()
            w=1+np.searchsorted(np.cumsum(np.sort(p)[::-1]),[.5,.75,.9])
            assert np.array_equal(w,ans[i,j*5:j*5+3])
    assert ans[:,[3,8]].max()<1e-10 and not ans[:,[4,9]].any()
    print('NumPy vs CUDA passed',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('rank',type=int)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--test',action='store_true')
    opt=p.parse_args()
    T.set_default_dtype(T.float64)
    T.cuda.set_device(opt.rank)
    smoke()
    data=setup(N,L)
    path=Path('results/pockets')
    path.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    total=0
    for chunk in range(opt.rank,256,8):
        target=path/f'{chunk:03}.npz'
        if not opt.test and target.exists(): continue
        ids=np.arange(chunk*4096,(chunk+1)*4096)
        low,high=boundaries(ids)
        out=[]
        for s in range(0,len(ids),opt.batch):
            sl=slice(s,s+opt.batch)
            out.append(compute(data, low[sl],high[sl],64))
            if opt.test and s>=opt.batch*2: break
        vals=T.cat(out).cpu().numpy()
        assert np.isfinite(vals).all() and vals[:,[3,8]].max()<1e-9 and not vals[:,[4,9]].any()
        total+=len(vals)
        print(json.dumps(dict(rank=opt.rank,chunk=chunk,states=total,seconds=time.monotonic()-start,
              max_GiB=T.cuda.max_memory_allocated()/2**30,drift=vals[:,[3,8]].max(),
              median_ratio=float(np.median(vals[:,7]/vals[:,2])))),flush=True)
        if opt.test: return
        tmp=target.with_suffix('.tmp.npz')
        np.savez(tmp,ids=ids,low=low,high=high,W8=vals[:,:3].astype(np.int32),
                 WL=vals[:,5:8].astype(np.int32),norm_error=vals[:,[3,8]],mismatch=vals[:,[4,9]].astype(np.int32))
        tmp.replace(target)
if __name__=='__main__': main()
