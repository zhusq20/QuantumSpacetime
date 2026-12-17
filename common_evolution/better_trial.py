"""Additional independent pairwise Monte Carlo check for the closest cases."""
import json
import numpy as np
from pathlib import Path
from pulse import classify
rng=np.random.default_rng(399391)
probs=json.loads(Path('results/pulse.json').read_text())['probs']
out={}
for k,l in [('C','D'),('C','mix')]:
    records=[]
    for p,q in zip(np.asarray(probs[k]),np.asarray(probs[l])):
        r=np.array([classify(p,q,10**6,rng,50000) for j in range(20)])
        records.append(dict(accuracy=r.mean(),se=r.std(ddof=1)/np.sqrt(len(r))))
    out[k+'_'+l]=records
print(out)
Path('results/pair_repeat.json').write_text(json.dumps(out,indent=2))
