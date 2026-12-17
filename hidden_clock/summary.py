from pathlib import Path
import json, csv
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def test_return(p):
    with np.load(p) as d:
        # Give equal weight to each system and exclude the supplied initial state.
        return dict(case=p.stem,**{k:float(d[k][1:].mean()) for k in d.files if k!='seed'})
def double_row(p):
    with np.load(p) as d,np.load('results/perturb/'+p.name) as x:
        assert d['n_top']==2 and set(int(d[str(i)+'_which']) for i in [0,1])=={0,1}
        assert all(np.array_equal(d[str(i)+'_route'].shape,(8,)) for i in [0,1])
        ids=d['perm']>=len(d['perm'])-6
        a=d['perm']>=len(d['perm'])-3
        assert np.array_equal(d['screen']<1e-10,ids)
        assert np.array_equal(x['screen']<1e-10,a)
        return dict(case=p.stem,core=len(ids)-6,eligible=int(ids.sum()),flat=float(d['flat']),
            counts_ok=int(np.array_equal(d['counts'],[6,4,2,0,0,0])),
            both_graphs=int(d['0_exact'] and d['1_exact']),maxerr=max(float(d[k+'_error']) for k in ['0','1']),
            worst=min(d[k+'_fid'].min() for k in ['0','1']),after=int(x['A_only']),
            min_A=x['f0'].min(),last_B=x['f1'][-1],curve_B=x['f1'],
            curve_A=x['f0'],curve_before=np.minimum(d['0_fid'],d['1_fid']),
            excluded_min=d['screen'][~ids].min(),after_excluded_min=x['screen'][~a].min())
def write(rows,name):
    with open('results/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(test_return,sorted(Path('results/forecast').glob('*.npz'))))
        d=list(pool.map(double_row,sorted(Path('results/double').glob('*.npz'))))
    assert len(rows)==424 and len(d)==272
    write(rows,'out_of_sample')
    u={k:np.array([x[k] for x in d]) for k in d[0] if k!='case'}
    curves={k:u[k].mean(0).tolist() for k in u if k.startswith('curve_')}
    for z in d:
        for k in curves:z.pop(k)
    write(d,'two_clocks')
    f={k:np.quantile([r[k] for r in rows],[0,.05,.5,.95,1]).tolist() for k in rows[0] if k!='case'}
    v={k:sum(int(x) for x in u[k]) for k in ['counts_ok','both_graphs','after']}
    v.update({k:float(u[k].min()) for k in ['worst','min_A','excluded_min','after_excluded_min']})
    v.update({k:float(u[k].max()) for k in ['maxerr','last_B','flat']})
    print(v)
    for k,a in f.items():print(k,'%.6g %.6g %.6g %.6g %.6g'%tuple(a))
    print(curves['curve_B'])
    Path('results/summary.json').write_text(json.dumps(dict(double=v,curves=curves,quantiles=f),indent=2))
if __name__=='__main__':main()
