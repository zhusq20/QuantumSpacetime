"""Finite shots under the proposal's pi/2 pulse. Run with OPENBLAS_NUM_THREADS=1."""
from pathlib import Path
import json
import multiprocessing as mp
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent/"prior"/"same-state"))
from pilot import bands, density_change, frequency_ratio

L=500
N=L*L+2
SITES=[1,3,5]
TIMES=np.array([[.005,.01,.02],[.25,.5,1.],[1.,2.,4.]])
SHOTS=[10**4,10**5,10**6]
K,E=bands(L)
OCC=E['A']<0
# Pair k and -k exactly; the end points are nondegenerate.
F=np.cos(K[:N//2+1,None]*SITES)*(2./N)
F[[0,-1]]*=.5
M=np.concatenate([F,F*OCC[:N//2+1,None]],1).astype(complex)
def simulate(task):
    family,p=task
    left,right=family
    spec=(1-p)*E[left]+p*E[right]
    assert np.array_equal(spec<0,OCC)
    v=np.exp(-1j*TIMES.ravel()[:,None]*spec[:N//2+1])@M
    u,w=v[:,:3],v[:,3:]
    probs=.5+2*((1j-1)*u*w.conj()).real+abs(u)**2
    hole=2*abs(np.fft.ifft(OCC*np.exp(-64j*spec)))**2
    assert abs(hole.sum()-1)<1e-10
    top=1+np.searchsorted(np.cumsum(np.sort(hole)[::-1]),.9)
    return probs.reshape(3,9),top

def classify(p,q,shots,rng,trials=20000):
    # Equal prior probabilities, exact likelihood, including finite-time bias.
    A=rng.binomial(shots,p,size=(trials,len(p)))
    B=rng.binomial(shots,q,size=(trials,len(q)))
    def test(z):
        return z@np.log(p/q)+(shots-z)@np.log((1-p)/(1-q))
    return ((test(A)>0).sum()+(test(B)<0).sum())/(2*trials)

def pair_trials(rng):
    items=dict(A=('AA',0),B=('BB',0),C=('CC',0),D=('DD',0),mix=('CA',1e-6))
    d={k:simulate(t)[0] for k,t in items.items()}
    for k in 'ABCD':
        check=np.array([.5+density_change(E[k],OCC,t)[SITES] for t in TIMES.ravel()])
        assert np.max(abs(check-d[k].reshape(-1,3)))<2.e-12
    results={}
    for x,y in [('A','B'),('C','D'),('C','mix')]:
        rows=[]
        for p,q in zip(d[x],d[y]):
            acc=[classify(p,q,n,rng) for n in SHOTS]
            # Total variation for independent trials bounded by sqrt(1-affinity^2).
            # Use differences of square roots for close pairs.
            hell=.5*np.sum((np.sqrt(p)-np.sqrt(q))**2+(np.sqrt(1-p)-np.sqrt(1-q))**2)
            upper=.5*(1+min(1.,np.sqrt(2*max(SHOTS)*hell)))
            rows.append(dict(accuracy=acc,upper_at_1M=upper,max_gap=max(abs(p-q))))
        results[x+'_'+y]=rows
    results['frequency_C_mix']=[frequency_ratio(L,p) for p in (0.,1.e-6)]
    results['probs']={k:v.tolist() for k,v in d.items()}
    return results

def continuous(rng):
    # Calibration hypotheses and a separate continuous, off-grid test set.
    grid=np.linspace(0,1,1025)
    test=rng.uniform(0,1,2048)
    assert not np.isin(test,grid).any()
    with mp.get_context('fork').Pool(24) as pool:
        rows=pool.map(simulate,[('AB',z) for z in np.r_[grid,test]],chunksize=8)
    probs=np.stack([r[0] for r in rows])
    W=np.array([r[1] for r in rows])
    train=probs[:len(grid)]
    truth=probs[len(grid):]
    wt=W[len(grid):]
    stats=[]
    chosen=[]
    for t in range(len(TIMES)):
        bank=train[:,t]
        stat=[]
        for n in SHOTS:
            x=rng.binomial(n,truth[:,t])
            idx=np.argmax(x@np.log(bank).T+(n-x)@np.log1p(-bank).T,axis=1)
            chosen.append(idx)
            rel=abs(W[idx]/wt-1)
            stat.append(dict(median_abs_eta=np.median(abs(grid[idx]-test)),
                             median_rel_W=np.median(rel),q95_rel_W=np.quantile(rel,.95),
                             within=[int((rel<=q+1.e-12).sum()) for q in (.05,.1,.2)]))
        stats.append(stat)
    np.savez('results/pulse.npz',grid=grid,test=test,W=W,probs=probs,chosen=np.stack(chosen).reshape(3,3,-1))
    return stats

if __name__=='__main__':
    rng=np.random.default_rng(20261217)
    results=pair_trials(rng)
    print(json.dumps({k:v for k,v in results.items() if k!='probs'},indent=1),flush=True)
    results['AB_continuous']=continuous(rng)
    print(json.dumps(results['AB_continuous'],indent=1))
    Path('results/pulse.json').write_text(json.dumps(results,indent=2))
