"""Undo planted labels only after inference, score all ticks and a held-out trajectory."""
from pathlib import Path
import numpy as np
import torch as t
import csv,sys
from audit import truth
from source import reference
from forecast import generate
def score(p):
    N,i=map(int,p.stem.split('_'))
    with np.load('results/sealed/'+p.name) as y,np.load(p) as d:
        z=dict(y)
        ax=d['axes'];ids=d['ids']
        tick,j,h,R=truth(z,ids,ax)
        n=len(j)
        t.manual_seed(920001+N*10000+i)
        v=t.randn((1,1<<n),device='cuda',dtype=t.complex128)
        v/=t.linalg.vector_norm(v)
        a=generate(v,R,j,h,z['beta'],len(tick))
        b=generate(v,d['F'],d['J'],d['h'],d['beta'],len(tick))
        target=tick[d['r']]
        g=(a.conj()@b.T).abs().square().cpu().numpy()[target,np.arange(len(tick))]
        dot=abs((ax[ids]*reference(z)[ids,:,2]).sum(1))
        return dict(case=p.stem,clock=int(np.array_equal(ids,np.flatnonzero(z['order']>=n))),
              time=int(np.array_equal(target,np.arange(len(tick)))),graph=int(np.array_equal(j!=0,d['J']!=0)),
              max_angle_deg=np.arccos(np.clip(dot.min(),0.,1.))*180/np.pi,
              residual=float(d['err']),test_min=g[1:].min(),test_mean=g[1:].mean())
def main(rank):
    t.cuda.set_device(rank)
    root=Path('results/spectral')
    rows=[score(p) for p in sorted(root.glob('*.npz'))[rank::8]]
    with open(root/f'scores{rank}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main(int(sys.argv[1]))
