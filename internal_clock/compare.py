"""Run after blind_only.py, only now unseal the original run's predictions for comparison."""
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def compare(p):
    with np.load(p) as x: d=dict(x)
    n=int(p.stem[1:])
    def cmp(k):
        with np.load(f'results/blind/{n}_{k}.npz') as z:
            return all(np.allclose(d[key][k],z[key][0],atol=1e-8,rtol=0) for key in d)
    with ThreadPoolExecutor(8) as pool: return list(pool.map(cmp,range(len(d['J']))))
flags=sum((compare(p) for p in sorted(Path('predictions').glob('n*.npz'))),[])
assert len(flags)==800 and all(flags)
print('Matched all four outputs for all 800 anonymous inputs.')
