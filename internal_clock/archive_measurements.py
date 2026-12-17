"""Compact primary blind input. No outcome key or truth in this file."""
import os
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from decode import observe,CACHE
def counts(pair):
    n,k=pair
    rng=np.random.default_rng(12170000+n*10000+k)
    x=np.load(CACHE/f'{n}_{k}.npy')
    a=observe(x,10000,rng)
    c=np.rint((a+1)*5000).astype(np.uint16)
    assert np.allclose(2.*c/10000-1,a,rtol=0,atol=0)
    return c
Path('observations').mkdir(exist_ok=True)
for n,b in [(27,32),(25,128),(20,128),(16,512)]:
    with ThreadPoolExecutor(6) as pool:
        data=np.stack(list(pool.map(counts,[(n,k) for k in range(b)])))
    np.savez_compressed(f'observations/n{n}.npz',plus_counts=data)
    print(n,b,flush=True)
