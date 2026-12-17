"""Full count exchange with no requirement for unanimity."""
import sys,time,csv
from pathlib import Path
import numpy as np
import ctypes as c
import torch as t
from upstream.guard import start
from council import binomial
LIB=c.CDLL(str(Path(__file__).with_name('libcompatible.so').resolve()))
LIB.compare.argtypes=[c.c_void_p]*3+[c.c_int]*2
NAMES='p_shared p_split recognize_shared recognize_split adaptive_match_shared adaptive_match_split solo_match_shared solo_match_split adaptive_agree_shared adaptive_agree_split solo_agree_shared solo_agree_split balanced'.split()
def statistics(delta,n):
    p=binomial(n,.5+delta)
    w=((p+p.flip(-1))*.5).contiguous()
    posterior=t.sigmoid((2*t.arange(n+1,device=p.device)-n)*t.logit(.5+delta)[...,None]).contiguous()
    out=t.zeros((len(delta),len(NAMES)),dtype=t.float64,device=delta.device)
    assert t.cuda.current_stream()==t.cuda.default_stream() and p.dtype==t.float64
    ret=LIB.compare(posterior.data_ptr(),w.data_ptr(),out.data_ptr(),n+1,len(out))
    if ret:raise RuntimeError(ret)
    return out.cpu().numpy()
def main(rank):
    start(rank)
    dest=Path('results/compatible');dest.mkdir(exist_ok=True)
    with np.load(f'results/survey/{rank}.npz') as data:
        key=data['case'];d=t.as_tensor(data['delta'],device='cuda')
    with np.load(f'results/council/{rank}.npz') as ch:
        solo=ch['solo'];rounds=ch['rounds']
    b=(np.arange(8)[:,None]>>np.arange(3))&1
    same=(b[:,None]==b[None,:]).mean(-1)
    st=time.monotonic()
    with open(dest/f'{rank}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=['case','n']+NAMES);w.writeheader()
        for j,n in enumerate(rounds[:8]):
            M=statistics(d,int(n))
            v=solo[:,j]
            check=np.c_[(v[:,7]*same[7]).sum(-1),(v[:,1:7]*same[1:7]).sum(-1).mean(1),
                v[:,7,0]+v[:,7,7],(v[:,1:7,0]+v[:,1:7,7]).mean(1)]
            err=np.max(np.abs(check-M[:,[6,7,10,11]]))
            assert max(err,np.max(abs(M[:,:2]-1)),np.max(abs(M[:,2:4].mean(1)-M[:,-1])))<1e-9
            for k,row in zip(key,M):w.writerow(dict(case=k,n=n,**dict(zip(NAMES,row))))
            print(n,err,time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
