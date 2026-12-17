"""Full histories in two unknown frames. Both frames encode the same input isometry."""
import torch as t
import numpy as np
import csv
from upstream.prepare import C,generate
from upstream.alternative import alternate
from upstream.plans import SIZES

def jobs():
    with open('upstream/prior.csv') as f:
        previous=[row for row in csv.DictReader(f) if row['arm']=='local']
    for r in sorted(previous,key=lambda x:x['case']):
        yield r['case'],int(r['seed']),int(r['case'].split('_')[0]),r
    for shape in range(5):
        for i in range([192,192,192,224,224][shape]):
            yield f'new_{shape}_{i:03}',4681000+shape*1000+i,shape,None

def encode(w):
    T=w['dims'][0]
    m=len(w['H'])
    v,h=t.linalg.eigh(w['H'])
    j=t.arange(T,device=v.device)[:,None]
    powers=(h[None]*t.exp(-1j*j*v)[:,None,:])@h.mH
    F=w['frame']@t.kron(w['basis'].contiguous(),t.eye(m,device=v.device,dtype=C))
    return F,powers

def build(task):
    case,seed,shape,prior=task
    x,A=generate(seed,SIZES[shape][0])
    B=alternate(A,np.random.default_rng(seed+84000))
    ds=A['dims']
    T=ds[0];m=len(A['H']);D=m*T
    if prior:
        assert tuple(map(int,[prior['D'],prior['T'],prior['a_edges'],prior['b_edges']]))==(D,T,len(A['edges']),len(B['edges']))
    fa,ua=encode(A);fb,ub=encode(B)
    assert len(A['edges'])!=len(B['edges'])
    delta=fa@ua.reshape(D,m)-fb@ub.reshape(D,m)
    err=t.linalg.vector_norm(delta,dim=0).max()/np.sqrt(T)
    L=fb.mH@fa
    z=L.reshape(T,m,T,m).permute(0,2,1,3).reshape(T*T,-1)
    purity=((z@z.mH/m/T).abs()**2).sum()
    return dict(F=t.stack([fa,fb]),powers=t.stack([ua,ub]),dims=ds,change=L,
        meta=dict(case=case,seed=seed,cohort='original' if prior else 'new',shape=shape,T=T,D=D,
            edgeA=len(A['edges']),edgeB=len(B['edges']),purity=float(purity),eq_err=float(err)))
