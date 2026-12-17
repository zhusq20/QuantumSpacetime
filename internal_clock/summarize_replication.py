import numpy as np, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def read(k):
    with np.load(f'results/replication/{k}.npz') as z:return dict(z)
with ThreadPoolExecutor(8) as pool: records=list(pool.map(read,range(128)))
d={k:np.stack([a[k] for a in records]) for k in records[0]}
p=np.take_along_axis(d['perm'],d['route'],axis=1)
exact=(p==np.arange(32)).all(1)
graph=d['score'][:,3].astype(bool)
f=d['aligned'][:,1]
degree=(d['J']!=0).sum(2)
out=dict(total=len(records),graph=int(graph.sum()),base_joint=int((graph&d['score'][:,0].astype(bool)).sum()),
     order=int(exact.sum()),joint=int((graph&exact).sum()),
     degree=[int(degree.min()),int(degree.max())],joint_minF90=int((graph&exact&(f.min(1)>.9)).sum()),
     med_meanF=np.median(f.mean(1)),med_finalF=np.median(f[:,-1]),minF=f.min(),maxF=f.max())
print(out)
Path('results/replication.json').write_text(json.dumps(out,indent=2))
