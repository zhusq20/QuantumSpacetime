from pathlib import Path
import json, csv, sys
import numpy as np
root=Path('results/spin')
out={}
summary=[]
for n,total in [(16,8192),(25,1024),(30,128)]:
    files=sorted([f for f in root.glob(f'n{n}_*_*.npz') if 'tmp' not in f.name])
    records=[]
    for f in files:
        with np.load(f) as z:
            cases=z['cases'].tolist()
            M=z['M'].tolist()
            shots=z['shots'].tolist()
            records.append({k:z[k] for k in ['label','scores','forecasts','controls','seed']})
    if not records: continue
    assert len(set(int(d['seed']) for d in records))==len(files)
    d={k:np.concatenate([z[k] for z in records]) for k in ['label','scores','forecasts','controls']}
    b=len(d['scores'])
    if '--preview' not in sys.argv:
        assert b==total and d['label'].sum()*2==b
    f=d['forecasts']
    stats=dict(count=b,drift=f[:,:,:,2].max(),cases={},shots={})
    for i,c in enumerate(cases):
        item=dict(exact=int(d['controls'][:,i,1].sum()),F1=d['controls'][:,i,0].mean(),err=np.median(d['controls'][:,i,2]))
        for j,kind in enumerate(['product','haar']):
            y=f[:,j,i,0]
            item[kind]=dict(quantiles=np.quantile(y,[0,.05,.5,.95,1]).tolist(),
                           above99=int((y>=.99).sum()),mean=float(y.mean()),
                           median_Z_rmse=np.median(f[:,j,i,1]),
                           median_by_class=[np.median(y[d['label']==l]) for l in [0,1]])
        stats['cases'][c]=item
    for i,k in enumerate(shots):
        stats['shots'][k]={}
        for j,m in enumerate(M):
            a=d['scores'][:,i,j]
            stats['shots'][k][m]=dict(F1=a[:,0].mean(),exact=int(a[:,1].sum()),err=np.median(a[:,2]))
            summary.append([n,b,k,m,int(a[:,1].sum()),a[:,0].mean(),np.median(a[:,2])])
    out[n]=stats
    print(n,b,stats['drift'])
    for c,item in stats['cases'].items():
        print(c,'exact',item['exact'],'F1 %.5f  err %.5f'%(item['F1'],item['err']),
              'median product/haar %.8g %.8g  RMSE %.5f'%(item['product']['quantiles'][2],item['haar']['quantiles'][2],item['product']['median_Z_rmse']))
if '--preview' not in sys.argv:
    Path('results/spin.json').write_text(json.dumps(out,indent=2))
    with open('results/graph_scores.csv','w') as g:
        w=csv.writer(g)
        w.writerow(['spins','systems','shots_per_site_axis_input','inputs','exact_graphs','mean_edge_F1','median_relative_J_error'])
        w.writerows(summary)
