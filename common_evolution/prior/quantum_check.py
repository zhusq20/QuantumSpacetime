"""Independent checks for the proposed three-radius objective. Requires NumPy.
Run python quantum_check.py for the two table entries, ten baseline tests and
thermal controls. Add --enumerate to compare all connected graphs.
No external input files are used. The infinite-chain intervals are an inferred
input family. The finite thermal states are independent controls.
"""
import argparse
import numpy as np

FILLINGS = (0.24, 0.35, 0.44, 0.5, 0.62)
TOL = 1e-10

def interval(n, f):
    # Restriction of the infinite chain's Fermi sea |k| < pi f.
    x = np.arange(n)
    return f * np.sinc(f * (x[:, None] - x[None, :]))

def chain(n, periodic=False):
    a = np.diag(np.ones(n-1, dtype=bool), 1)
    a = a | a.T
    a[0,-1] = a[-1,0] = periodic
    return a

def thermal(adjacency, beta=2.):
    # Unit hopping, h = -A, chemical potential zero.
    e, u = np.linalg.eigh(-adjacency.astype(float))
    return (u * (1/(1+np.exp(beta*e)))) @ u.T

def strongest(c):
    # Keep all off-diagonal maxima, including ties, then symmetrize.
    x = np.abs(c)
    np.fill_diagonal(x, 0)
    a = (np.abs(x-x.max(axis=1, keepdims=True)) < 1.e-12) & (x>0)
    return a | a.T

def rows(c):
    # Cache normalized central rows for each subset. NaN denotes no direction.
    n = len(c)
    v = np.full((n, 2**n, n), np.nan)
    for mask in range(1, 2**n):
        a = np.flatnonzero((1<<np.arange(n)) & mask)
        eig, u = np.linalg.eigh(c[np.ix_(a,a)])
        if np.any((eig <= 0) | (eig >= 1)):
            raise ValueError("This check requires 0 < C_A < I. No clipping used.")
        k = (u*(np.log1p(-eig)-np.log(eig))) @ u.T
        np.fill_diagonal(k,0)
        for i,row in zip(a,k):
            length = np.linalg.norm(row)
            if length > TOL:
                v[i,mask,:] = 0
                v[i,mask,a] = row/length
    return v

def balls(graphs):
    # Reachability in at most 1, 2, 3 hops. Then check connectivity.
    n = graphs.shape[-1]
    a = graphs | np.eye(n, dtype=bool)
    b = a @ a
    d = b @ a
    conn = d
    hops = 3
    while hops < n-1:
        conn = conn @ conn
        hops *= 2
    masks = np.stack([x.astype(np.uint16) @ (1<<np.arange(n,dtype=np.uint16))
                      for x in (a,b,d)], axis=-1)
    return masks, conn.all(axis=(-2,-1))

def scores(masks, v):
    # masks: batch x center x radius, v: center x subset x column
    n = len(v)
    x = v[np.arange(n)[None,:,None], masks]
    m = x.mean(axis=2)
    h = .5*(m+m.transpose(0,2,1))
    scale = np.sum((x-m[:,:,None,:])**2, axis=(1,2,3))/(3*n)
    herm = np.sum((m-h)**2, axis=(1,2))/n
    return scale, herm, h

def score(a,v):
    masks,_ = balls(a[None])
    scale,herm,h = scores(masks,v)
    return (scale+herm)[0],h[0]

def all_graphs(n, block=8192):
    i,j = np.triu_indices(n,1)
    for start in range(0,2**len(i),block):
        ids = np.arange(start,min(start+block,2**len(i)))
        bits = ((ids[:,None] >> np.arange(len(i))) & 1).astype(bool)
        g = np.zeros((len(ids),n,n),dtype=bool)
        g[:,i,j] = g[:,j,i] = bits
        masks,connected = balls(g)
        yield masks[connected]

def exhaustive(n,tables):
    # counts for each reference: valid, strictly better, tied with truth, scale-only zero
    counts = np.zeros((len(tables),4),dtype=int)
    total = 0
    for masks in all_graphs(n):
        total += len(masks)
        for idx,(f,v,truth) in enumerate(tables):
            scale,herm,_ = scores(masks,v)
            loss = scale+herm
            counts[idx] += [np.isfinite(loss).sum(), (loss<truth-TOL).sum(),
                            (np.abs(loss-truth)<=TOL).sum(),(scale<=TOL).sum()]
    print('  connected',total)
    for (f,_,_), values in zip(tables,counts):
        print('  ',f,'valid, better, tied incl. truth, scale-only zeros:', *values)

def drift(c,h):
    # C_ij = <c_i^dagger c_j>, so C(t) = U.conj() C U.T
    e,u = np.linalg.eigh(h)
    U = (u*np.exp(-1j*e)) @ u.T
    return np.linalg.norm(U.conj()@c@U.T-c)/np.linalg.norm(c)

def thermal_control(n,periodic,tables):
    a = chain(n,periodic)
    actual = -a.astype(float)
    c = thermal(a)
    v = rows(c)
    f_real,h_real = score(a,v)
    f_full,h_full = score(~np.eye(n,dtype=bool),v)
    label = 'thermal-ring' if periodic else 'thermal-open'
    print(label, n, 'unit hopping, beta=2, mu=0')
    print(f'  real graph={f_real:.12g}  complete={f_full:.12g}  strongest exact={np.array_equal(strongest(c),a)}')
    for name,h in [('physical',actual),('fit on real graph',h_real),('fit on complete',h_full)]:
        print(f'  {name}  commutator norm={np.linalg.norm(h@c-c@h):.10g}  relative drift at t=1={drift(c,h):.10g}')
    if periodic:
        print('  max absolute entry error of h*(complete) vs -A/sqrt(2)',
              np.max(np.abs(h_full-actual/np.sqrt(2))))
    tables.append((label + '-true-graph',v,f_real))
    if periodic:
        tables.append((label + '-complete',v,f_full))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enumerate',action='store_true',help='also score all graphs on 6 and 7 vertices')
    args = parser.parse_args()
    for n in (6,7):
        a = chain(n)
        complete = ~np.eye(n,dtype=bool)
        tables = []
        print('Interval length', n, flush=True)
        for f in FILLINGS:
            c = interval(n,f)
            v = rows(c)
            actual,_ = score(a,v)
            full,_ = score(complete,v)
            baseline = np.array_equal(strongest(c),a)
            print(f'  f={f:.2f}  path={actual:.9f}  complete={full:.9f}  strongest exact={baseline}')
            tables.append((f,v,actual))
        if n==7:
            thermal_control(n,False,tables)
            thermal_control(n,True,tables)
        if args.enumerate:
            exhaustive(n,tables)
    # An additional even-sized ring. Compare two graphs only.
    thermal_control(8,True,[])

if __name__=='__main__':
    main()
