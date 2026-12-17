"""Four correlated mixed states with two possible independent decompositions."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch as t
from plans import cases
from prepare import generate,haar,array,rr
from guard import start,ready
from discover import Rejected
from dense import pairs
from infer import from_frame
from judge import assess
from study import save

def mixed(tr,seed,alternative=None):
    g=rr(seed+19219)
    ds=tr['dims'];D=len(tr['frame'])
    r=haar(ds[0])
    for d in ds[1:]:r=t.kron(r.contiguous(),haar(d).contiguous())
    ps=[array(g.permutation(np.linspace(.3,1.7,D))/D) for _ in [0,1]]
    # The decoy pair is related to the real pair by ONE common random unitary.
    seq=[]
    fw=haar(D) if alternative is None else alternative
    for w in (tr['frame'],fw):
        v=w@r
        seq.extend([(w*ps[0])@w.mH,(v*ps[1])@v.mH])
    order=g.permutation(4)
    return [seq[i] for i in order],tuple(np.flatnonzero(order<2))
def attempt(ds,F,states):
    try:return from_frame(ds,F,states)
    except Rejected:return None
def blind(densities,states):
    results=[]
    for pair,ds,F in pairs(densities):
        p=attempt(ds,F,states)
        results.append((pair,ds,F,p))
    return results
def one(g,i,d):
    seed=9518012+1000*g+i
    x,tr=generate(seed,d)
    states=x['states']
    del x
    rho,real=mixed(tr,seed)
    results=blind(rho,states)
    winners=[row for row in results if row[-1] is not None]
    ok=len(winners)==1 and winners[0][0]==real
    key=f'{g}_{i:03}'
    row=dict(case=key,D=len(states),T=tr['dims'][0],train=states.shape[1],seed=seed,pairs=len(results),
            pass_count=len(winners),real_found=int(any(r[0]==real for r in results)),
            selected=int(ok),decoy_pass=sum(r[0]!=real for r in winners),ok=0)
    if ok:
        r=winners[0][-1]
        row.update(assess(r,tr))
        row.update(gap=float(r['gap']),runner=float(r['other']))
        if i==0 and g<5:
            save('results/contest_examples/'+key+'_input',dict(states=states,densities=t.stack(rho)))
            save('results/contest_examples/'+key+'_truth',dict(**tr,real=real))
            save('results/contest_examples/'+key+'_output',dict(**r,pair=winners[0][0]))
    # Remove cross-system agreement: independently rotate the common history span
    # (same pure-state Gram matrix) without rotating the mixed preparations.
    bad=haar(len(states))@states
    row['null_pass']=sum(attempt(ds,F,bad) is not None for _,ds,F,_ in results)
    return row

def main(rank):
    start(rank)
    root=Path('results/contest');root.mkdir(exist_ok=True)
    Path('results/contest_examples').mkdir(exist_ok=True)
    z=time.monotonic()
    with (root/f'{rank}.jsonl').open('w') as f:
        for num,(g,i,d) in enumerate(cases()[rank::8]):
            if num%8==0:ready()
            v=one(g,i,d)
            f.write(json.dumps(v)+'\n');f.flush()
            print(v['case'],v['pairs'],v['pass_count'],v['ok'],v['null_pass'],time.monotonic()-z,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
