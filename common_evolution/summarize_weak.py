import json
import numpy as np
from pathlib import Path
from weak import SIZES,ETAS

results={}
for l in SIZES:
    parts=[np.load(f'results/weak/{l}-{i}.npz') for i in range(8)]
    t=np.concatenate([z['t'] for z in parts])
    assert np.array_equal(np.sort(t),np.arange(1,513))
    w=np.concatenate([z['W'] for z in parts],axis=1)[:,np.argsort(t)]
    r=w/w[:1]
    def first(ok):
        return np.where(ok.any(1),1+ok.argmax(1),-1)
    cross=r>=2
    stable=np.logical_and.reduce([cross[:,j:j+505] for j in range(8)])
    result=dict(n=l*l+2,max_error=max(z['norm_error'].max() for z in parts),
                first=first(cross).tolist(),eight=first(stable).tolist(),w64=w[:,63].tolist())
    results[l]=result
    print(l,'first hits',result['first'],'stable',result['eight'])
    np.savez(f'results/weak/L{l}.npz',t=np.arange(1,513),eta=ETAS,W=w)
    for z in parts: z.close()
for key in ('first','eight'):
    x=np.array(results[SIZES[-1]][key])[1:6]
    print(key,'slope vs 1/eta',np.polyfit(np.log2(1/np.array(ETAS[1:6])),np.log2(x),1)[0])
Path('results/weak.json').write_text(json.dumps(results,indent=2))
