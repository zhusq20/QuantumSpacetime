from pathlib import Path
import json
import numpy as np

def read(folder):
    files=sorted(Path('results',folder).glob('*.npz'))
    assert len(files)==64
    values=[]
    for p in files:
        with np.load(p) as d:values.append(dict(d))
    x={k:np.concatenate([a[k] for a in values]) for k in values[0]}
    order=np.argsort(x['ids'])
    assert np.array_equal(x['ids'][order],np.arange(512))
    return {k:v[order] for k,v in x.items()}
def Q(x): return np.quantile(x,[0,.05,.5,.95,1]).tolist()
def num(b):return int(np.count_nonzero(b))
d=read('rotor')
out={}
for key in ['score1000','score100','score10','K4','K8','K12','even_true','even_folded','lifted','scrambled']:
    x=d[key]
    out[key]=dict(graph=num(x[:,0]),exact=num(x[:,1]),exact_and_test_under1deg=num((x[:,1]>0)&(x[:,4]<np.pi/180)),
                  train_rmse=Q(x[:,3]),test_rmse=Q(x[:,4]),mean_interval_error=Q(x[:,5]),max_interval_error=Q(x[:,6]),
                  reversed=num(x[:,7]==-1))
    print(key,out[key]['graph'],out[key]['exact'],out[key]['exact_and_test_under1deg'],np.round(np.median(x,0)[3:6],7))
idx=d['labels']
err=np.abs(np.angle(np.exp(1j*(d['new']*d['score1000'][:,7:8]-idx[:,24:]*(2*np.pi/2048)))))
out['nearest_bin_new']=num(err<np.pi/2048)
out['max_even_identity_diff']=float(d['even_identity'].max())
out['nearest_bin_total']=int(err.size)
out['test_error_rad']=Q(err)
out['ambiguous_even_count']=int(sum(len(set(a%1024))<len(a) for a in idx))
e=read('haar')
out['haar']={k:dict(quantiles=Q(e[k]),above99=num(e[k]>.99),count=int(e[k].size)) for k in ['F','fixed','swapped']}
w=read('winding')
for m in ['1000','10','1']:
    a=abs(w['diff'+m])
    out['hand'+m]=dict(correct_winding=num(abs(w['w'+m])==w['mult']),couplings=num(w['couplings'+m]),
        correct_all_32_within1deg=num((a<np.pi/180).all(1)),max_error=Q(a.max(1)),test_rmse=Q(np.sqrt((a[:,24:]**2).mean(1))))
print(out['haar'])
print(out['hand1000'],out['hand10'],out['hand1'])
print(out['nearest_bin_new'],out['test_error_rad'],out['ambiguous_even_count'])
Path('results/rotor.json').write_text(json.dumps(out,indent=2))
