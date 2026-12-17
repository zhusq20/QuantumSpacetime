"""Full-span identity test with incompatible numbers of sites, local dimensions and clock lengths."""
from pathlib import Path
import time,sys,csv
import torch as t
import numpy as np
from guard import start,ready
from prepare import interaction,C,norm,haar,rr

def powers(U,T):
    v=t.eye(len(U),device='cuda',dtype=C)
    seq=[v]
    for _ in range(1,T):seq.append(U@seq[-1])
    return t.stack(seq)
def cycle(n):
    return [(i,i+1) for i in range(n-1)]+[(0,n-1)]
def compare(n,idx):
    seed=6723000+1000*n+idx;g=rr(seed)
    ds=[2]*n
    M=2**n;D=6*M
    W=haar(D)
    A=powers(interaction(ds,[(j,j+1) for j in range(n-1)],g)[0],6)
    history=(W.reshape(D,6,M).transpose(0,1)@A).transpose(0,1).contiguous()
    V=history.sum(1)/np.sqrt(6)
    fresh=norm(t.randn(M,8,device='cuda',dtype=C))
    target=V@fresh
    for T in (6,3):
        b=[4]*(n//2)
        if T==3:b=[2]+b
        edges=cycle(len(b)) if T==6 else [(0,k) for k in range(1,len(b))]
        H=interaction(b,edges,g)[0]
        B=powers(H,T)
        # A random global change of matter coordinates. In the 3-tick model
        # only an M-dimensional subspace of the larger matter space is prepared.
        R=haar(D//T)
        embed=R.reshape(D//T,6//T,M).sum(1)/np.sqrt(6//T)
        f=t.fft.fft(t.eye(6,dtype=C,device='cuda'),norm='ortho')
        q=t.eye(6,dtype=C,device='cuda');q[1:,1:]=haar(5)
        Q=f@q@f.mH
        WX=(Q.T@history.transpose(0,1).reshape(6,-1)).reshape(6,D,M).transpose(0,1)
        WX=WX.reshape(D,T,D//T).transpose(0,1)@R.mH
        WB=(WX@B.mH).transpose(0,1).reshape(D,D)
        rhs=WB.reshape(D,T,D//T).transpose(0,1)
        inter=(rhs@(B@embed)).sum(0)/np.sqrt(T)
        predicted=WB@(B@(embed@fresh)).reshape(D,-1)/np.sqrt(T)
        yield dict(seed=seed,D=D,T=T,original_sites=n,other_sites=len(b),rank=M,
          available_dimension=D//T,all_columns=float(t.linalg.norm(V-inter)/np.sqrt(M)),
          max_column=float(t.linalg.vector_norm(V-inter,dim=0).max()),
          test_error=float(t.linalg.vector_norm(target-predicted,dim=0).max()),
          unitary=float(t.linalg.norm(WB.mH@WB-t.eye(D,device='cuda',dtype=C))/np.sqrt(D)))
def main(rank):
    start(rank)
    root=Path('results/dimensions');root.mkdir(exist_ok=True)
    st=time.monotonic()
    with (root/f'{rank}.csv').open('w') as f:
        w=None
        for n in [6,8]:
            ready()
            for i in range(rank,64,8):
                for row in compare(n,i):
                    if not w:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
                    w.writerow(row)
                print(n,i,row['test_error'],time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
