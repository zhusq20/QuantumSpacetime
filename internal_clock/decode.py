"""Condition on anonymous pointer outcomes. Only counts enter infer.fit()."""
import sys,os
import numpy as np
from pathlib import Path
from infer import fit
CACHE=Path(os.environ.get('CLOCK_CACHE','cache'))
NAMES=['full','one','eight','32','shots1000','shots100','blur10','blur30','unpaired','traced']
def observe(x,shots,rng):
    return 2.*rng.binomial(shots,np.clip(.5*(1+x),0,1))/shots-1

def scenarios(x,p,rng):
    a=observe(x,10000,rng)
    yield a
    yield a[:,:1]
    yield a[:,:8]
    yield a[:,:32]
    for m in [1000,100]: yield observe(x,m,rng)
    # Readout errors occur between physical neighbours before random relabelling.
    s=x[np.argsort(p)]
    mid=.5*(s[np.r_[0,0:len(x)-1]]+s[np.r_[1:len(x),len(x)-1]])
    for alpha in [.1,.3]: yield observe((1-alpha)*x+alpha*mid[p],10000,rng)
    unpaired=a.copy()
    for i in range(a.shape[1]): unpaired[:,i]=a[rng.permutation(len(x)),i]
    yield unpaired
    yield observe(np.broadcast_to(x.mean(0),x.shape),10000,rng)

def audit(result,true):
    route,angle,J,h=result
    ticks=true['perm'][route]
    p=J!=0
    q=true['J']!=0
    pairs=np.triu_indices(len(ticks),1)
    return [float((np.diff(ticks)==1).all()),(np.diff(ticks)==1).mean(),
            (ticks[pairs[0]]<ticks[pairs[1]]).mean(),float((p==q).all()),
            2*(p&q).sum()/(p.sum()+q.sum()),np.linalg.norm(J-true['J'])/np.linalg.norm(true['J']),
            abs(angle-true['angle']),np.sqrt(np.mean((h-true['h'])**2))]

def decode(n,k,verbose=False):
    name=f'{n}_{k}'
    out=Path(f'results/blind/{name}.npz')
    if not verbose and out.exists(): return
    rng=np.random.default_rng(12170000+n*10000+k)
    x=np.load(CACHE/f'{name}.npy')
    with np.load(f'results/sealed/{name}.npz') as d: true=dict(d)
    estimates=[fit(a) for a in scenarios(x,true['perm'],rng)]
    r,t,j,h=map(np.array,zip(*estimates))
    scores=np.array([audit(z,true) for z in estimates])
    if verbose:
        print('truth',true['angle'],true['perm'][r[0]])
        print(t, np.round(scores,4))
    else:
        tmp=out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,route=r,angle=t,J=j,h=h,scores=scores,names=NAMES)
        tmp.replace(out)
if __name__=='__main__':
    import multiprocessing as mp
    Path('results/blind').mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1: decode(int(sys.argv[1]),int(sys.argv[2]),True)
    else:
        tasks=[(n,k) for n,b in [(27,32),(25,128),(20,128),(16,512)] for k in range(b)]
        with mp.Pool(8) as pool: pool.starmap(decode,tasks,chunksize=4)
