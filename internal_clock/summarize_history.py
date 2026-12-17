from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, json, csv
from decode import NAMES
from scipy.sparse.csgraph import shortest_path
def q(x):
    return np.quantile(x,[0,.05,.5,.95,1]).tolist()
def num(x):return int(np.count_nonzero(x))
def one(key):
    n,k=key
    def load(d):
        with np.load(f'results/{d}/{n}_{k}.npz') as z:return dict(z)
    a,b,z=map(load,['blind','replay','sealed'])
    assert list(a['names'])==NAMES
    order=z['perm'][b['route']]
    locs=z['perm'][a['route']]
    pos=(locs==np.arange(32))
    acc=(order==np.arange(32))
    assert np.array_equal(pos.all(1),a['scores'][:,0].astype(bool))
    y=np.r_[a['scores'][:,0],acc.all()]
    graph=b['F']
    assert np.allclose(b['aligned'][0],graph[locs[0],np.arange(32)])
    assert np.allclose(b['aligned'][1],graph[order,np.arange(32)])
    assert np.isfinite(b['aligned']).all()
    actual=shortest_path(z['J']!=0,unweighted=True,directed=False)
    est=shortest_path(a['J'][0]!=0,unweighted=True,directed=False)
    return dict(n=n,k=k,kind=int(z['kind']),score=a['scores'],time=y,order=order,base=locs[0],
                err=z['max_norm_error'],fid=b['aligned'],modelF=graph.diagonal(),
                distance=float((actual==est)[np.triu_indices(n,1)].mean()),beta=z['angle'])

def stats(d):
    z={}
    A=d['score']
    for j,name in enumerate(NAMES):
        a=A[:,j]
        z[name]=dict(exact_order=num(a[:,0]),exact_graph=num(a[:,3]),
            joint=num(a[:,0]*a[:,3]),F1=a[:,4].mean(),fraction_correct_links=a[:,1].mean(),
            fraction_correct_pairs=a[:,2].mean(),med_relative_J_error=np.median(a[:,5]),
            med_angle_error=np.median(a[:,6]))
    exact=d['time'][:,-1].astype(bool)
    main=d['time'][:,0].astype(bool)
    edge=A[:,0,3].astype(bool)
    match=d['fid'][:,1]
    z['replay']=dict(count=len(edge),exact_order=num(exact),joint=num(edge&exact),
        improved=num(exact&~main),worse=num(main&~exact),all_pairs_graph=d['distance'].mean(),
        median_F_across_ticks=q(np.median(match,1)),mean_F_across_ticks=q(match.mean(1)),
        end_F=q(match[:,-1]),worst_F_across_ticks=q(match.min(1)),mean_base_F=q(d['fid'][:,0].mean(1)),
        no_sort_error_end_F=q(d['modelF'][:,-1]),joint_and_meanF90=num(edge&exact&(match.mean(1)>=.9)),
        joint_and_minF90=num(edge&exact&(match.min(1)>=.9)),max_normalization_error=d['err'].max())
    return z

if __name__=='__main__':
    with ThreadPoolExecutor(16) as pool:
        items=list(pool.map(one,[(n,k) for n,b in [(16,512),(20,128),(25,128),(27,32)] for k in range(b)]))
    d={k:np.stack([it[k] for it in items]) for k in items[0]}
    np.savez_compressed('results/history_summary.npz',**d)
    out={'all':stats(d)}
    for n in (16,20,25,27):
        out[str(n)]=stats({k:v[d['n']==n] for k,v in d.items()})
    for kind in (0,1):
        out['kind'+str(kind)]=stats({k:v[d['kind']==kind] for k,v in d.items()})
    Path('results/history.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out['all'],indent=1))
    with open('results/history.csv','w') as g:
        w=csv.writer(g)
        w.writerow(['group','case','systems','exact_graph','exact_time','both'])
        for tag,x in out.items():
            print(tag,x['full']['joint'],x['replay']['joint'],x['replay']['mean_F_across_ticks'][2],x['replay']['end_F'][2])
            for c,m in x.items():w.writerow([tag,c,x['replay']['count'],m.get('exact_graph',x['full']['exact_graph']),m['exact_order'],m['joint']])
