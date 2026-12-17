"""Sanity checks for the research proposal. Only Python 3 and NumPy required.
Use python pilot.py. The static state is represented by its occupied modes,
never by an N x N dense matrix. These are noiseless, labelled controls.
"""
import numpy as np


def bands(L):
    assert L >= 8 and L % 4 == 0
    n = L*L+2
    k = np.arange(n) * (2*np.pi/n)
    x = np.cos(k)
    a = -x*(1+.6*np.cos(4*k))
    b = -x*(1+.6*np.cos(L*k))
    c = -x**3*(.5+x*x)
    d = c - .01*np.cos(5*k)  # A counterexample to using just two sensors
    return k, dict(A=a, B=b, C=c, D=d)


def volumes(n, steps, radius):
    visited = {0}
    outer = {0}
    for _ in range(radius):
        outer = {(i+d)%n for i in outer for s in steps for d in (s,-s)}-visited
        visited.update(outer)
        yield len(visited)


def density_change(e, occupied, t):
    # Phase pi/2 at site 0. D=I+(i-1)|0><0|, P'=D P D^dagger.
    # Return diagonal of U (P'-P) U^dagger, using two circulant columns.
    u = np.exp(-1j*t*e)
    v = np.fft.ifft(u)
    w = np.fft.ifft(u*occupied)
    return (2*((1j-1)*v*w.conj()).real
            + 2*occupied.mean()*np.abs(v)**2)


def ratios(L):
    k, e = bands(L)
    n = len(k)
    occ = np.cos(k)>0
    assert occ.sum() == n//2
    corr = np.fft.ifft(occ).real
    print(f'\nL={L} N={n} particles={occ.sum()}')
    print('model   occupied differences   links(+/-)    R3_exact  R3(dt=.01)  R5_exact   delta_n_3(1)  delta_n_5(1)')
    for name, band in e.items():
        mismatch = np.count_nonzero((band<0) != occ)
        assert mismatch == 0
        h = np.fft.ifft(band).real
        edges = np.flatnonzero(np.abs(h[:n//2]) > 1.e-10).tolist()
        assert edges == ([1,L-1,L+1] if name=='B' else [1,3,5])
        slopes = 2*h*corr
        dt = .01
        finite = density_change(band,occ,dt)/dt
        test = density_change(band,occ,1.)
        assert abs(test.sum()) < 1.e-10
        r = lambda y: abs(y[3]*corr[1]/(y[1]*corr[3]))
        print(f'{name:5s} {mismatch:14d} {str(edges):>17}   {r(slopes):.7f}  {r(finite):.7f}  {abs(h[5]/h[1]):.7f}    {test[3]:+.7f}     {test[5]:+.7f}')
    if L==128:
        print('r    A (also C)    B')
        vs = [list(volumes(n,steps,32)) for steps in [[1,3,5],[1,L-1,L+1]]]
        for j in (1,2,4,8,16,32):
            print(j,vs[0][j-1],vs[1][j-1])
            assert vs[0][j-1]==10*j-3 and vs[1][j-1]==4*j*j+2*j+1
    print('S(L-1) in B:',2*np.fft.ifft(e['B']).real[L-1]*corr[L-1])


def frequency_ratio(L, lam):
    # Particle-hole gaps between k_F-q and k_F+q; q=pi/N,3pi/N.
    # Evaluate sin(q) directly for accurate cubic gaps near k_F.
    q = np.array([1.,3.])*np.pi/(L*L+2)
    x = np.sin(q)
    gaps = 2*(lam*x*(1+.6*np.cos(4*q))+(1-lam)*x**3*(.5+x*x))
    return gaps[1]/gaps[0]


def basic_tests():
    for size in (32,64,128,256):
        ratios(size)
    print('\nL       A           C        mix(1e-6)  mix(1e-8)')
    for size in (32,64,128,256,512):
        print(size, *(f'{frequency_ratio(size,p):.7f}' for p in (1.,0.,1e-6,1e-8)))


def hole_size(e,occupancy,t,levels=(.5,.75,.9)):
    # The normalized state c_0|GS> has one missing orbital P|0>/sqrt(P_00).
    p = np.abs(np.fft.ifft(occupancy*np.exp(-1j*t*e)))**2 / occupancy.mean()
    assert abs(p.sum()-1.) < 1.e-10
    return 1+np.searchsorted(np.cumsum(np.sort(p)[::-1]),levels)


if __name__ == '__main__':
    # Verify the FFT calculation against a small direct diagonalization.
    k,models = bands(8)
    n=len(k)
    occ = models['A']<0
    for name, spec in models.items():
        weights = {'A':{1:1.,3:.3,5:.3},'B':{1:1.,7:.3,9:.3},
                   'C':{1:1.,3:7/16,5:1/16},'D':{1:1.,3:7/16,5:1/16+.01}}[name]
        h = np.zeros((n,n))
        for d,amp in weights.items():
            h += -.5*amp*(np.roll(np.eye(n),d,axis=1)+np.roll(np.eye(n),-d,axis=1))
        eig,u=np.linalg.eigh(h)
        p=u[:,eig<0]@u[:,eig<0].T
        assert np.max(np.abs(p[:,0]-np.fft.ifft(occ))) < 1.e-10
        U=(u*np.exp(-1j*eig))@u.T
        D=np.eye(n,dtype=complex)
        D[0,0]=1j
        exact = np.diag(U@(D@p@D.conj().T-p)@U.conj().T).real
        assert np.max(abs(exact-density_change(spec,occ,1.)))<1.e-10
        hole=abs(U@p[:,0])**2/p[0,0]
        assert np.max(abs(hole-2*abs(np.fft.ifft(occ*np.exp(-1j*spec)))**2))<1.e-10
    print('Dense-matrix checks passed on 66 modes for A, B, C and D.')
    basic_tests()
    lsize=512
    k,e=bands(lsize)
    occ=e['A']<0
    print('\nHole experiment, L=512, N=262146. Entries count sites.\nt   A(50%,75%,90%)    B(50%,75%,90%)')
    for t in (8,16,32,64,128):
        print(t,*[hole_size(e[model],occ,t) for model in ('A','B')])

    print('\nL=512: interpolating A to B, W90 at t=4,8,16,32,64,128')
    for eta in (0,1/64,1/32,1/16,1/8,1/4,.5,1):
        mix=(1-eta)*e['A']+eta*e['B']
        print(eta,*[hole_size(mix,occ,t)[-1] for t in (4,8,16,32,64,128)])
