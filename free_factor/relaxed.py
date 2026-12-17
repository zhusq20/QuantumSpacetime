"""Post hoc diagnostic. Always nominate the smallest relative rank residual, even when the spectral test rejects."""
import json,sys,time
from pathlib import Path
import torch as t
import numpy as np
from guard import start,ready
from plans import cases
from prepare import generate,haar,norm
from discover import factor,Rejected
from infer import from_frame
from judge import alignment,assess

LEVELS=[0.,1e-6,1e-5,1e-4,1e-3,1e-2,.05]
def rows(g,i,d):
    seed=7138200+g*1000+i
    x,tr=generate(seed,d)
    a=x['first'];b=x['second'];y=x['states']
    G=haar(len(y));noisea=G@a@G.mH
    G=haar(len(y));noiseb=G@b@G.mH
    h=t.randn_like(y)
    z=norm(h-y*(y.conj()*h).sum(0))
    stream=factor(a,b)
    for arm in ['mixed','history']:
        for eps in LEVELS:
            item=dict(case=f'{g}_{i:03}',D=len(y),T=tr['dims'][0],seed=seed,arm=arm,eps=eps,
                      factor_ok=0,clock_detected=0,ok=0,reason='scored')
            try:
                if arm=='mixed':
                    ds,F=factor(a*(1-eps)+noisea*eps,b*(1-eps)+noiseb*eps)
                    states=y
                else:
                    ds,F=stream
                    states=y*np.sqrt(1-eps**2)+eps*z
                _,site=alignment(tr['frame'].mH@F,tr['dims'],ds)
                item.update(factor_ok=int(site>.99),factor_score=float(site))
                r=from_frame(ds,F,states,tail=True)
                item.update(clock_detected=1,gap=float(r['gap']))
                item.update(assess(r,tr))
            except Rejected as e:item.update(reason=str(e))
            yield item

def main(rank):
    start(rank)
    root=Path('results/relaxed');root.mkdir(exist_ok=True)
    z=time.monotonic()
    with (root/f'{rank}.jsonl').open('w') as f:
        for num,(g,i,d) in enumerate(cases()[rank::8]):
            if i>=32 or g>4:continue
            if num%8==0:ready()
            for item in rows(g,i,d):
                f.write(json.dumps(item)+'\n')
            f.flush()
            print(g,i,time.monotonic()-z,t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
