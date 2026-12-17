from pathlib import Path
import json
import numpy as np
out={}
for n,count in [(16,8192),(25,1024),(30,128)]:
    m=[]
    for path in sorted(Path('results/fields').glob(f'n{n}_*_*.npz')):
        with np.load(path) as z:
            m.append(z['metrics'])
    m=np.concatenate(m)
    assert len(m)==count and np.isfinite(m).all()
    out[n]={}
    for i,name in enumerate(('omitted','fitted')):
        a=m[:,i]
        out[n][name]=dict(exact=int(a[:,1].sum()),F1=a[:,0].mean(),
                         fidelity=np.quantile(a[:,3],[0,.05,.5,.95,1]).tolist(),
                         exact_fid_median=np.median(a[a[:,1]>0,3]),above99=int((a[:,3]>.99).sum()),
                         max_norm_error=a[:,4].max())
print(json.dumps(out,indent=1))
Path('results/fields.json').write_text(json.dumps(out,indent=2))
