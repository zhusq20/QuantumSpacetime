import numpy as np
import json,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from predict import TAGS
from find import select
from audit import truth
from source import reference
def row(p):
    with np.load(p) as d, np.load('results/sealed/'+p.name) as u, np.load('results/blind/'+p.name) as b:
        z=dict(u)
        n=len(z['J']);order=z['order']
        planted=np.flatnonzero(order>=n)
        out=dict(N=len(order),k=len(planted),case=p.stem,seed=z['seed'].item())
        for s in ['exact','1000','10000','100000','1000000']:
            m=None if s=='exact' else int(s)
            raw=b[s]
            idx,_,v,e=select(raw,m)
            out['clock_'+s]=int(np.array_equal(planted,idx))
            out['estimated_k_'+s]=len(idx)
            if s=='exact':
                out['degenerate']=int(e[planted,1].min()<1.e-14)
                out['min_other']=v[order<n].min()
                out['max_clock']=v[planted].max()
                out['centered_other_min']=select(raw-raw.mean(0))[2][order<n].min()
                for ns in [1,2,3,4,8,16,32]:
                    out['preps_'+str(ns)]=int(np.array_equal(planted,select(raw[:ns])[0]))
            if m:
                out['magnitude_'+s]=int(np.array_equal(np.sort(np.argsort(np.mean(raw**2,axis=(0,2)))[:len(planted)]),planted))
                out['fixed_z_'+s]=int(np.array_equal(np.sort(np.argsort(np.mean(raw[:,:,2]**2,axis=0))[:len(planted)]),planted))
        for lab in ['local','pair']:
            for s in TAGS:
                key=lab+'_'+s+'_'
                if key+'ids' not in d or not out['clock_'+s]:
                    out.update({key+x:0 for x in ['axis5','time','graph','all']})
                    continue
                ids,ax,r,beta,F,J,h=[d[key+x] for x in ['ids','axes','r','beta','F','J','h']]
                tick,j,fields,ref=truth(z,ids,ax)
                axes=reference(z)[ids,:,2]
                err=np.arccos(np.clip(abs((ax[ids]*axes).sum(1)),0,1)).max()*180/np.pi
                pred=tick[r]
                clockok=np.array_equal(pred,np.arange(len(r)))
                graphok=np.array_equal(j!=0,J!=0)
                out[key+'axis_deg']=err
                out[key+'axis5']=int(err<5)
                out[key+'time']=int(clockok)
                out[key+'graph']=int(graphok)
                out[key+'all']=int(clockok and graphok)
                out[key+'adjacent']=float((np.diff(pred)==1).mean())
                out[key+'Jerr']=float(np.linalg.norm(abs(j)-abs(J))/np.linalg.norm(j))
                out[key+'betaerr']=abs(beta.item()-z['beta'].item())
    return out
def aggregate(rows):
    d={}
    for name in rows[0]:
        a=np.array([x[name] for x in rows if name in x])
        if name in ['case','seed','N','k'] or name.startswith('estimated_k_'): continue
        if name.endswith(('_deg','err','adjacent','_min')) or name in ['min_other','max_clock']:
            d[name]=np.quantile(a,[0,.05,.5,.95,1]).tolist()
        else:d[name]=int(a.sum())
    return dict(count=len(rows),**d)
if __name__=='__main__':
    paths=sorted(Path('results/predictions').glob('*.npz'))
    with ThreadPoolExecutor(6) as pool:r=list(pool.map(row,paths))
    result={'all':aggregate(r)}
    for v in ('k','N'):
        for value in sorted(set(x[v] for x in r)):
            result[v+str(value)]=aggregate([x for x in r if x[v]==value])
    Path('results/eval.json').write_text(json.dumps(result,indent=2))
    with open('results/eval.csv','w') as g:
        w=csv.DictWriter(g,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    print(result['all'])
    for c,a in result.items():
        print(c,a['count'],[a[key+x] for key in ('local_exact_','pair_exact_','pair_100000_','pair_10000_') for x in ['time','graph','all']])
