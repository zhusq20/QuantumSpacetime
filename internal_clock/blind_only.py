"""CPU reconstruction from anonymous counts. No imports from simulator or scoring code."""
from pathlib import Path
import numpy as np
from infer import fit
out=Path('predictions')
out.mkdir(exist_ok=True)
for filename in sorted(Path('observations').glob('n*.npz')):
    # Use exactly the same binary division as in the generator.
    with np.load(filename) as z:
        a=2.*z['plus_counts']/10000-1
    r,b,j,h=map(np.array,zip(*(fit(x) for x in a)))
    np.savez_compressed(out/filename.name,route=r,angle=b,J=j,h=h)
    print(filename,len(j))
