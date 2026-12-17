"""Decode the archived matrices on CPU. Labels are never opened in the decode command."""
import sys
from pathlib import Path
import numpy as np
import torch as t
from infer import infer,from_frame
from dense import pairs
from discover import Rejected
t.set_num_threads(2)
def data(path):
    with np.load(path) as f:return {k:t.from_numpy(f[k]) for k in f}
def encode(v):
    return v.resolve_conj().numpy() if t.is_tensor(v) else v
def decode():
    root=Path('results/replayed')
    root.mkdir(exist_ok=True)
    for p in sorted(Path('results/anonymous').glob('*.npz')):
        result=infer(**data(p))
        np.savez(root/p.name,**{k:encode(v) for k,v in result.items()})
        print(p.stem,result['dims'],flush=True)
    for p in sorted(Path('results/contest_examples').glob('*_input.npz')):
        d=data(p)
        winners=[]
        for ids,ds,F in pairs(d['densities']):
            try:res=from_frame(ds,F,d['states'])
            except Rejected:continue
            winners.append(dict(**res,pair=ids))
        assert len(winners)==1
        np.savez(root/('dense_'+p.name),**{k:encode(v) for k,v in winners[0].items()})
        print(p.stem,winners[0]['dims'],flush=True)
def score():
    from judge import assess
    count=0
    for p in sorted(Path('results/replayed').glob('*.npz')):
        if p.name.startswith('dense_'):
            real=Path('results/contest_examples')/p.name[6:].replace('_input','_truth')
        else:real=Path('results/sealed')/p.name
        x=data(p);y=data(real)
        if 'pair' in x:assert t.equal(x['pair'],y['real'])
        for a in (x,y):
            a['dims']=a['dims'].tolist();a['edges']=a['edges'].numpy()
        x['weights']=x['weights'].numpy()
        z=assess(x,y)
        print(p.stem,z['ok'],z['min_F'],flush=True)
        assert z['ok']
        count+=1
    assert count==25
    print('Verified',count)
if __name__=='__main__':
    if sys.argv[1]=='decode':decode()
    elif sys.argv[1]=='score':score()
    else:raise ValueError('expected decode or score')
