from pathlib import Path
import sys,time,csv
import numpy as np
import torch as t
from worlds import jobs,build
from sensor import measure
from upstream.guard import start,ready

def sample(task):
    a=build(task);meta=a['meta']
    g=np.random.default_rng(119231+meta['seed'])
    n=len(a['dims'])-1
    pairs=[(i,j) for i in range(n) for j in range(n) if i!=j]
    pr=g.permutation(len(pairs))[:3]
    rows=[measure(a,*pairs[k],g) for k in pr]
    vals={}
    for key in rows[0]:
        if key=='basis':continue
        x=[o[key] for o in rows]
        vals[key]=t.stack(x).cpu().numpy() if t.is_tensor(x[0]) else np.array(x)
    if meta['case'].endswith('_000'):
        q={f'Z{j}':r['basis'].cpu().numpy() for j,r in enumerate(rows)}
        np.savez('results/examples/'+meta['case']+'.npz',dims=a['dims'],F=a['F'].cpu().numpy(),
                 powers=a['powers'].cpu().numpy(),**q,**vals)
    for k in ['delta','delta0','s','r','index']:
        for j,v in enumerate(vals[k]):meta[k+str(j+1)]=v
    for k in ['port_err','marginal_err','covariant_err','covariant_TV','passive']:meta[k]=vals[k].max()
    return meta,{k:vals[k] for k in ['joint','delta','delta0','signalP','s','r']}

def main(rank):
    start(rank)
    for k in ['survey','examples']:Path('results',k).mkdir(exist_ok=True)
    st=time.monotonic()
    data=[]
    with open(f'results/survey/{rank}.csv','w') as f:
        for i,task in enumerate(list(jobs())[rank::8]):
            if i%16==0:ready()
            meta,x=sample(task)
            if i==0:w=csv.DictWriter(f,fieldnames=list(meta));w.writeheader()
            w.writerow(meta);f.flush()
            data.append(dict(**x,case=meta['case']))
            if i%4==0 or i==147:print(i,meta['case'],meta['D'],meta['port_err'],time.monotonic()-st,t.cuda.max_memory_allocated()/2**20,flush=True)
    np.savez_compressed(f'results/survey/{rank}.npz',**{k:np.stack([v[k] for v in data]) for k in data[0]})
if __name__=='__main__':main(int(sys.argv[1]))
