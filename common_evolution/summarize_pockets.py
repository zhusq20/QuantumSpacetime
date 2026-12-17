import numpy as np, json
from pathlib import Path
from pockets import N, L, SIDE, boundaries

zs=[np.load('results/pockets/%03d.npz'%i) for i in range(256)]
d={k:np.concatenate([z[k] for z in zs]) for k in zs[0].files}
for z in zs: z.close()
assert np.array_equal(d['ids'],np.arange(SIDE**2))
a,b=boundaries(d['ids'])
assert np.array_equal(a,d['low']) and np.array_equal(b,d['high'])
assert len(np.unique(a*N+b))==SIDE**2
u,v=np.cos((np.array([a,b])+.5)*(2*np.pi/N))
assert np.min(abs(u+v))>1e-12 and np.min(abs(.5+u*v))>1e-12
# Independent window check at the lower Fermi edge, no near-zero gap subtraction.
def gap(j):
    q=(2*np.pi/N)*(a+.5)
    s=j*np.pi/N
    left=-2*np.sin(q-s/2)*np.sin(-s/2)
    right=-2*np.sin(q+s/2)*np.sin(s/2)
    return left*(u-v+left),right*(u-v+right)
gl,gr=gap(1)
hl,hr=gap(3)
out=dict(N=N,L=L,states=len(a),mismatch=int(d['mismatch'].sum()),norm_error_max=d['norm_error'].max(),
         min_abs_g1=abs(u+v).min(), min_abs_g0=abs(.5+u*v).min())
for lam in (0,1e-12,1e-10,1e-8,1e-6):
    r=(hl**3-hr**3+lam*(hl-hr))/(gl**3-gr**3+lam*(gl-gr))
    out['R_'+str(lam)]=np.quantile(r,[0,.05,.5,.95,1]).tolist()
for i,level in enumerate([50,75,90]):
    x=d['W8'][:,i]
    y=d['WL'][:,i]
    ratio=y/x
    ind=ratio.argmin()
    out[str(level)]=dict(quantiles=np.quantile(ratio,[0,.01,.05,.25,.50,.75,.95,.99,1]).tolist(),
        at_least_twice=int((y>=2*x).sum()),larger=int((y>x).sum()),
        medians=[float(np.median(x)),float(np.median(y))],
        worst=[int(i) for i in [ind,a[ind],b[ind],x[ind],y[ind]]])
print(json.dumps(out,indent=2))
Path('results/pockets.json').write_text(json.dumps(out,indent=2))
