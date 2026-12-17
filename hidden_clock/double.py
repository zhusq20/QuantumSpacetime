"""Connected two-clock counterexample. No column or marginal probability marks the clock."""
import time,sys
from pathlib import Path
import numpy as np
import torch as t
from engine import gpu,permute
from alternatives import candidates,fit_phase,group

def energy(j,h):
    n=len(j)
    a=n//2
    def bits(m):
        return ((t.arange(1<<m,device='cuda')[:,None]>>t.arange(m,device='cuda'))&1).double()
    lo=bits(a);hi=bits(n-a);m=gpu(j);b=gpu(h)
    x=(lo*(lo@m[:a,:a])).sum(1)*.5+lo@b[:a]
    y=(hi*(hi@m[a:,a:])).sum(1)*.5+hi@b[a:]
    return ((hi@m[a:,:a])@lo.T+y[:,None]+x).reshape(-1)

def ensemble(n,idx):
    rng=np.random.default_rng(214000+n*1000+idx)
    t.manual_seed(981300+n*1000+idx)
    J=np.zeros((2,n,n));h=rng.uniform(-.09,.09,(2,n))
    # Distinct topologies with the same number of core vertices.
    v=np.arange(n); cols={16:4,20:5,24:6}[n]
    for i,ds in enumerate([[(v+1)%n],[v//cols*cols+(v+1)%cols,(v+cols)%n]]):
        for d in ds:J[i,v,d]=rng.uniform(.1,.28,n)*rng.choice([-1,1],n)
    J+=J.transpose(0,2,1).copy()
    attach=int(rng.integers(n));g=rng.uniform(.055,.125)
    perm=rng.permutation(n+6)
    a=t.arange(8,dtype=t.float64,device='cuda')[:,None,None]
    b=a.transpose(0,1)
    interaction=g*((t.arange(1<<n,device='cuda')>>attach)&1).double()
    base=(energy(J[0],h[0])*a+energy(J[1],h[1])*b+a*b*interaction)
    unity=t.polar(t.full_like(base,2.**(-(n+6)/2)),-base)
    del base
    vals=[]
    for q in range(3):
        phase=t.rand(1<<n,device='cuda',dtype=t.float64)*(2*np.pi)
        z=unity*t.polar(t.ones_like(phase),phase)
        vals.append(permute(z.reshape(1,-1),perm))
        del z
    return vals,dict(perm=perm,J=J,h=h,attach=attach,g=g)

def forecast(w,ids,route,J,h):
    x=group(w,ids)[0]
    e=energy(J,h)
    vals=[]
    for k in range(1,len(route)):
        delta=-k*e
        pred=x[route[0]]*t.polar(t.ones_like(delta),delta)
        vals.append(abs(t.vdot(pred,x[route[k]]))**2*len(route)**2)
    return t.stack(vals).cpu().numpy()

def one(n,index):
    (u,v,w),info=ensemble(n,index)
    flat=float((u.abs()*2**((n+6)/2)-1).abs().max())
    top,score,counts,rho=candidates(u,v)
    result=dict(**info,flat=flat,screen=score,counts=counts,rho=rho,n_top=len(top))
    for k,(ids,route) in enumerate(top):
        j,h=fit_phase(u,ids,route)
        f=forecast(w,ids,route,j,h)
        # Independent graph and order scoring starts here.
        perm=info['perm'];which=perm[ids]
        c=0 if set(which)==set(range(n+3,n+6)) else (1 if set(which)==set(range(n,n+3)) else -1)
        exact=False; err=np.inf
        if c!=-1:
            a=np.zeros((n+6,n+6));a[:n,:n]=info['J'][c]
            extras=n+c*3+np.arange(3)
            a[extras,info['attach']]=a[info['attach'],extras]=(1<<np.arange(3))*info['g']
            ix=perm[np.setdiff1d(np.arange(n+6),ids)]
            truth=a[np.ix_(ix,ix)]
            exact=np.array_equal(j!=0,truth!=0)
            err=np.max(abs(abs(j)-abs(truth)))
        result.update({str(k)+'_'+key:val for key,val in dict(ids=ids,route=route,J=j,h=h,fid=f,
                       which=c,exact=exact,error=err).items()})
    return result
def main(rank,smoke):
    t.cuda.set_device(rank)
    p=Path('results/double');p.mkdir(exist_ok=True)
    start=time.monotonic()
    for n,count in [(16,128),(20,128),(24,16)]:
        for k in range(rank,count,8):
            d=one(n,k)
            if k//8%4==0:
                print(n,k,d['counts'],d['n_top'],[(d[f'{i}_which'],d[f'{i}_exact'],d[f'{i}_fid'].min())
                     for i in range(d['n_top'])],time.monotonic()-start,flush=True)
            if smoke:return
            np.savez_compressed(p/f'{n}_{k}.npz',**d)
        t.cuda.empty_cache()
if __name__=='__main__':main(int(sys.argv[1]),'--test' in sys.argv)
