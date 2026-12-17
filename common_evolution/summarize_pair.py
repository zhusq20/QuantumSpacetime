from pathlib import Path
import numpy as np, json
root=Path('results/common_pair')
def read(paths):
    parts=[np.load(p) for p in paths]
    d={k:np.concatenate([z[k] for z in parts]) for k in parts[0].files}
    for z in parts: z.close()
    return d

d=read([root/f'{i:02d}.npz' for i in range(64)])
assert np.array_equal(d['ids'],np.arange(2**20))
base=read([Path(f'results/pockets/{i:03d}.npz') for i in range(256)])
def stats(a,b):
    return dict(n=len(a),ratio=np.quantile(b/a,[0,.05,.5,.95,1]).tolist(),
                larger=int((b>a).sum()),twice=int((b>=2*a).sum()),medians=[np.median(a),np.median(b)])
out={'max_norm_err':float(d['norm_error'].max())}
for i,level in enumerate((50,75,90)):
    out[str(level)]=stats(d['A'][:,i],d['B'][:,i])
subsets={}
for n in (2**20,2**22):
    for t in (16,32,64,128):
        z=read([root/f'check_{r}_{n}_{t}.npz' for r in range(8)])
        ids=z['ids']
        assert len(np.unique(ids))==len(ids)
        v=z['values']
        subsets[n,t]=v
        if n==2**20 and t==64:
            assert np.array_equal(v[:,:3],base['W8'][ids]) and np.array_equal(v[:,5:8],base['WL'][ids])
        regular=((ids//1024)%8==7)&(ids%8==7)
        assert regular.sum()==16384
        w=base['WL'][ids,2]<2*base['W8'][ids,2]
        f=base['WL'][ids,0]<=base['W8'][ids,0]
        assert w.sum()==17 and f.sum()==78
        out[f'{n}_{t}']=dict(regular=stats(v[regular,2],v[regular,7]),miss17=stats(v[w,2],v[w,7]),small78=stats(v[f,0],v[f,5]))
for t in (16,32,64,128):
    a,b=subsets[2**20,t],subsets[2**22,t]
    out[f'convergence_{t}']=np.quantile(abs((a[regular,7]/a[regular,2])/(b[regular,7]/b[regular,2])-1),[.5,.95,1]).tolist()
print(json.dumps(out,indent=2))
Path('results/common_pair.json').write_text(json.dumps(out,indent=2))
