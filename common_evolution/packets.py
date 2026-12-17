"""Two species on the same graph. Free added-particle packets above k_F."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent/'prior'/'same-state'))
from pilot import bands

def run(l,q0,distance):
    k,e=bands(l)
    n=len(k)
    sigma=q0/8
    # Fourier amplitudes. Restrict to unoccupied modes of the shared sea.
    v=np.exp(-.25*((k-np.pi/2-q0)/sigma)**2)*(e['A']>0)
    v=v/np.linalg.norm(v)
    ix=np.flatnonzero(v>1e-20)
    rows=[]
    for a in (1.,.5):
        spec=a*e['A']+(1-a)*e['C']
        # Find the peak at a remote detector on a common absolute time grid.
        t=np.arange(0,int(distance*1.8)+1,2)
        z=v[ix]*np.exp(1j*distance*k[ix])/np.sqrt(n)
        p=np.concatenate([abs(np.exp(-1j*ts[:,None]*spec[ix])@z)**2 for ts in np.array_split(t,32)])
        pos=t[np.argmax(p)]
        # Independent check using the whole outgoing wave function.
        psi=np.fft.ifft(v*np.exp(-1j*pos*spec))*np.sqrt(n)
        assert abs(np.linalg.norm(psi)-1)<1e-10
        assert abs(abs(psi[distance])**2-p.max())<1e-12
        rows.append(dict(t=int(pos),speed=distance/pos,peak=p.max()))
    return dict(n=n,k_offset=q0,sigma=sigma,distance=distance,peaks=rows,ratio=rows[1]['t']/rows[0]['t'])

if __name__=='__main__':
    d=[run(500,q,8192) for q in (.08,.04,.02,.01)]
    print(d)
    Path('results/packets.json').write_text(json.dumps(d,indent=2))
