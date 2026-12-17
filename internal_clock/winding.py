"""Blinded calibration with one additional internal two-level hand."""
import sys,time
from pathlib import Path
import torch as t
import numpy as np
from rotor import data,score,angular,signals,noisy,D,BATCH,COUNT
from rotor_infer import infer,predict_new,unit,phase

def calibrate(a,q,J,hand):
    # Estimate a signed winding from the first 24 pointer outcomes. The physical
    # multiplier used in preparation is not given. Apply it to the new outcomes.
    choices=t.arange(-8,9,device=a.device)
    choices=choices[choices!=0]
    h=phase(hand)
    errors=1-t.cos(a[:,None]-choices[None,:,None]*h[:,None,:a.shape[1]])
    w=choices[errors.mean(2).argmin(1)]
    full=t.cat((a,q),1)
    lifted=angular(h+angular(full-w[:,None]*h)/w[:,None])
    return w,lifted,w[:,None,None]*J

def main(rank):
    t.cuda.set_device(rank);t.set_default_dtype(t.float64)
    p=Path('results/winding');p.mkdir(exist_ok=True)
    for chunk in range(COUNT//8//BATCH):
        ids=np.arange(BATCH)+(chunk*8+rank)*BATCH
        seed=8736000+int(ids[0])
        t.manual_seed(seed)
        g=np.random.default_rng(seed)
        mult=t.as_tensor(g.permutation([1]*4+[2]*4),device='cuda')
        A,labels,S,U=[t.as_tensor(np.stack(x),device='cuda') for x in zip(*(data(i) for i in ids))]
        A=A*mult[:,None,None]
        times=labels*(2*np.pi/D)
        z=noisy(signals(S,A,times[:,:24]),1000)
        v=noisy(signals(U,A,times[:,24:]),1000)
        a,J=infer(z,S)
        q=predict_new(v,U,J)
        out={}
        for m in [1000,10,1]:
            hand=noisy(unit(times),m)
            w,b,G=calibrate(a,q,J,hand)
            out[f'w{m}']=w.cpu().numpy()
            out[f'diff{m}']=angular(b-times).cpu().numpy()
            out[f'couplings{m}']=(A==G).all((1,2)).cpu().numpy()
        np.savez(p/f'{rank}_{chunk}.npz',ids=ids,mult=mult.cpu().numpy(),**out)
        print(chunk,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
