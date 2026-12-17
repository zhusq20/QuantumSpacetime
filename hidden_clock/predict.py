"""No ground truth is opened. Fit order, frames and graph for each anonymous record."""
import sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from find import select,fit
TAGS=['exact','100000','10000']
def one(path):
    out=Path('results/predictions')/path.name
    joint=Path('results/joint')/path.name
    if not joint.exists() or out.exists():return
    results={}
    with np.load(path) as b, np.load(joint) as p:
        for label,data in [('local',b),('pair',p)]:
            for key in TAGS:
                if 'obs'+key not in data:continue
                m=None if key=='exact' else int(key)
                ids,ax,_,_=select(b[key],m)
                if label=='pair':ax=data['axes'+key]
                obs=data['obs'+key]
                if obs.shape[1]>32: continue
                r,angle,frame,J,h=fit(obs)
                for name,v in dict(ids=ids,axes=ax,r=r,beta=angle,F=frame,J=J,h=h).items():
                    results[label+'_'+key+'_'+name]=v
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**results)
    tmp.replace(out)
if __name__=='__main__':
    Path('results/predictions').mkdir(exist_ok=True)
    with Pool(8) as p: p.map(one,sorted(Path('results/blind').glob('*.npz')),chunksize=2)
