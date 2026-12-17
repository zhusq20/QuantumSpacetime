"""Once a unanimous result is copied to memory, later unanimous agreement is a return probability."""
from pathlib import Path
import sys,time
import numpy as np
from upstream.guard import start,ready
from network import t,SIZES,fast,simple,theta,STEPS

def run(rank):
    start(rank)
    root=Path('results/retention');root.mkdir(exist_ok=True)
    st=time.monotonic()
    for n in SIZES:
        ready()
        with np.load(f'results/network/{n}_{rank}.npz') as d:
            w=d['weights'];ids=d['ids']
        fn=fast if n>=10 else simple
        size=min(len(ids),2**(25-n))
        y=np.concatenate([fn(n,w[i:i+size],unanimous=True)[0] for i in range(0,len(ids),size)])
        assert abs(y[:,:,0]-1).max()<1.e-9 and abs(y[:,1,4]-np.cos(theta)**(2*n)).max()<1.e-11
        np.savez(root/f'{n}_{rank}',ids=ids,stats=y)
        print(n,len(ids),float(y[:,16,4].mean()),time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
