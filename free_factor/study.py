from pathlib import Path
import json,sys,time
import numpy as np
import torch as t
from plans import cases
from prepare import generate
from guard import start,ready
from discover import Rejected
from infer import infer
from judge import assess

def run(x,truth):
    try:r=infer(**x)
    except Rejected as e:return dict(ok=0,why=str(e)),None
    v=assess(r,truth)
    v.update(why='scored',gap=float(r['gap']),runner=float(r['other']),residual=float(r['residual']))
    return v,r

def save(p,x):
    def host(v):
        if t.is_tensor(v):return v.detach().resolve_conj().cpu().numpy()
        return v
    np.savez(p,**{k:host(v) for k,v in x.items()})
def main(rank):
    start(rank)
    root=Path('results/main');root.mkdir(exist_ok=True)
    for d in ['anonymous','sealed','predicted']:Path('results',d).mkdir(exist_ok=True)
    z=time.monotonic()
    with (root/f'{rank}.jsonl').open('w') as f:
        for num,(g,i,d) in enumerate(cases()[rank::8]):
            if num%8==0:ready()
            seed=7138200+g*1000+i
            x,tr=generate(seed,d)
            v,r=run(x,tr)
            key=f'{g}_{i:03}'
            v.update(seed=seed,case=key,D=int(np.prod(d)),T=tr['dims'][0],num_factors=len(d),
                     train=x['states'].shape[1],edges=len(tr['edges']))
            f.write(json.dumps(v)+'\n');f.flush()
            if i==0 or (g<4 and i<4):
                save('results/anonymous/'+key,x);save('results/sealed/'+key,tr)
                if r:save('results/predicted/'+key,r)
            print(key,v['ok'],v.get('min_F'),v.get('strength_error'),time.monotonic()-z,t.cuda.max_memory_allocated()/2**20,flush=True)
            del x,tr,r
if __name__=='__main__':main(int(sys.argv[1]))
