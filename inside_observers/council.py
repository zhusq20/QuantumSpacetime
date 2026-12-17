"""Exact Born weights by contraction of local memory and communication registers.
No random trials or sampled votes are used for reported probabilities."""
from pathlib import Path
from upstream.guard import start
import torch as t
import numpy as np
import time,sys
DT=t.float64
ROUND=[1,3,7,15,31,63,127,255,511,1023,2047]

def codes(dev):
    return (t.arange(8,device=dev)[:,None]>>t.arange(3,device=dev))&1

def binomial(n,p):
    j=t.arange(n+1,device=p.device,dtype=DT)
    c=t.lgamma(j[-1]+1)-t.lgamma(j+1)-t.lgamma(n-j+1)
    score=c+j*p[...,None].log()+(n-j)*(1-p[...,None]).log()
    return score.softmax(-1)
def kernels(delta,n,flip=0.,erase=False,communication=True):
    # h=1 means the readout is local to A; h=0 means B.
    # Each observer has n persistent parity records. Only the count is used.
    p=.5+delta
    dev=delta.device
    k=t.arange(n+1,device=dev)
    ll=(2*k-n)*t.logit(p)[...,None]
    P=binomial(n,p)
    rel=P[...,n//2+1:].sum(-1)
    # Incoming bit is one reversible majority readout from the previous observer.
    # Weights assume a common interface, even in the incompatibility controls.
    q=t.roll(rel,1,1)*(1-2*flip)+flip
    q=q.clamp(1e-15,1-1e-15)
    strength=t.logit(q) if communication else t.zeros_like(q)
    if erase:P=binomial(n,t.full_like(p,.5))
    tr=t.stack([P.flip(-1),P],2)
    # K[system, observer, local selector, private vote, received bit, final bit]
    # Ties retain the observer's original vote.
    own=k>n//2
    boxes=[]
    for a in [-1,1]:
        s=ll+a*strength[...,None]
        yes=t.where(s.abs()<=1e-12,own,s>0)
        local=[]
        for i in (False,True):
            mass=tr*(own==i)
            pos=(mass*yes[:,:,None,:]).sum(-1)
            local.append(t.stack([mass.sum(-1)-pos,pos],-1))
        boxes.append(t.stack(local,-2))
    K=t.stack(boxes,-2)
    # Difference between interventions do(message=1) and do(message=0),
    # after transmission. This is the effect of setting the incoming bit.
    influence=(K[...,1,1]-K[...,0,1]).sum(-1).mean(-1)
    return K,influence,rel

def contract(K,flip=0.):
    # Condition on all eight bit patterns of the physical interfaces.
    # Matrix products sum over the three private vote bits in a directed cycle.
    # B_i[message from previous, vote sent onward], sum product = trace(B0 B1 B2).
    G=K*(1-flip)+K.flip(-2)*flip
    b=codes(K.device)
    rows=[]
    for i in range(3):
        R=G[:,i].permute(0,1,4,3,2)
        rows.append(R[:,b[:,None,i],b[None,:,i]])
    P=(rows[0]@rows[1]@rows[2]).diagonal(dim1=-2,dim2=-1).sum(-1)
    assert float((P.sum(-1)-1).abs().max())<1e-11 and float(P.min())>-1e-13
    return P

def output_for(delta,n):
    local,_,rel=kernels(delta,n,communication=False)
    tensors=dict(solo=contract(local),reliability=rel)
    for q,tag in [(0.,'ring'),(.1,'q10'),(.25,'q25'),(.5,'q50')]:
        K,do,_=kernels(delta,n,q)
        tensors[tag]=contract(K,q)
        tensors[tag+'_do']=do
    # Unknown loss of action memories. The receiver still trusts the channel.
    K,_,_=kernels(delta,n,erase=True)
    tensors['erase']=contract(K)
    # Broken link: deliver an unrelated uniform bit without reweighting it.
    K,_,_=kernels(delta,n)
    tensors['wirecut']=contract(K,.5)
    return tensors
def main(rank):
    start(rank)
    dest=Path('results/council');dest.mkdir(exist_ok=True)
    with np.load(f'results/survey/{rank}.npz') as d:
        delta=t.as_tensor(d['delta'],device='cuda')
        base=t.as_tensor(d['delta0'],device='cuda')
        key=d['case']
    st=time.monotonic()
    results=[]
    for n in ROUND:
        a=output_for(delta,n)
        K,_,_=kernels(base,n,communication=False)
        a['first']=contract(K)
        K,_,_=kernels(base,n)
        a['first_ring']=contract(K)
        assert float((a['solo']-a['q50']).abs().max())<1e-10
        for k,v in a.items():
            if v.ndim==3:
                assert float((v-v.flip(1,2)).abs().max())<1.e-9,(k,n)
        results.append({k:v.cpu().numpy() for k,v in a.items()})
        print(n,time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
    np.savez_compressed(dest/f'{rank}.npz',case=key,rounds=ROUND,
             **{k:np.stack([a[k] for a in results],axis=1) for k in results[0]})
if __name__=='__main__':main(int(sys.argv[1]))
