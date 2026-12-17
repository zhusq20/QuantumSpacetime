"""Aggregate row-level outputs and check all cardinalities."""
import csv,json
from pathlib import Path
import numpy as np
root=Path('results')
def generate():
    for tag in ['main','contest','competing','robust','relaxed','twins','dimensions']:
        a=[]
        for rank in range(8):
            p=root/tag
            if tag in ('twins','dimensions'):
                with (p/f'{rank}.csv').open() as f:a.extend(list(csv.DictReader(f)))
            else:a.extend(json.loads(x) for x in (p/f'{rank}.jsonl').read_text().splitlines())
        with (root/(tag+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in a))));w.writeheader();w.writerows(a)
def rows(tag):
    with (root/(tag+'.csv')).open() as f:return list(csv.DictReader(f))
def n(a,key):
    return sum(int(x.get(key) or 0) for x in a)
def stat(a,k):
    y=np.array([float(x[k]) for x in a])
    return [float(y.min()),float(np.median(y)),float(y.mean()),float(y.max())]
def select(a,k,v):
    return [x for x in a if x[k]==str(v)]
def summary():
    d={}
    for tag in ['main','contest']:
        a=rows(tag);assert len(a)==len(set(x['case'] for x in a))==512
        d[tag]=dict(success=n(a,'ok'),train=n(a,'train'),heldout=8*len(a),
             forecast_cells=8*sum(int(x['T'])-1 for x in a),reversed=n(a,'rev'),
             **{k:stat(a,k) for k in ['factor_score','pointer','min_F','mean_F','still','shift','strength_error','multibody','gap','runner']})
        assert n(a,'ok')==512
        if tag=='contest':
            assert all(int(x['pairs'])==2 and int(x['pass_count'])==int(x['selected'])==1 for x in a)
            d[tag].update(false=n(a,'decoy_pass'),scrambled=n(a,'null_pass'))
    for arm in [0,1]:
        a=select(rows('twins'),'ref',arm)
        assert len(a)==len(set(x['seed'] for x in a))==512
        d['twin'+str(arm)]={k:stat(a,k) for k in (['train_max','unseen_max','unitary','purity']+
                   (['rho_error','clock_outside'] if arm else ['largest_pointer_overlap']))}
        assert max(float(x['unseen_max']) for x in a)<1e-11
    for arm in ['matter','local']:
        a=select(rows('competing'),'arm',arm)
        assert len(a)==len(set(x['case'] for x in a))==160
        assert all(int(x['valid'])==2 and float(x['b_min_F'])>.99999999 and float(x['a_min_F'])>.99999999 for x in a)
        d[arm]=dict(coarse=n(a,'coarse'),coarse_pass=n(a,'coarse_clock'),
            **{k:stat(a,k) for k in ['a_min_F','b_min_F','a_multibody','b_multibody','b_pointer','b_factor_score']})
        if arm=='local':assert all(x['a_edges']!=x['b_edges'] and x['a_graph']==x['b_graph']=='1' for x in a)
    for arm in ['mixed','history']:
        d[arm]=[]
        a=select(rows('robust'),'arm',arm);b=select(rows('relaxed'),'arm',arm)
        for eps in sorted(set(x['eps'] for x in a),key=float):
            x=select(a,'eps',eps);y=select(b,'eps',eps)
            assert len(x)==len(y)==len(set(i['case'] for i in x))==160
            assert [(v['case'],v['factor_ok']) for v in x]==[(v['case'],v['factor_ok']) for v in y]
            member=lambda v:int(v['factor_ok']) and int(v.get('member') or 0)
            read=lambda v:member(v) and float(v['pointer'])>.99
            d[arm].append(dict(eps=float(eps),factor=n(x,'factor_ok'),strict=n(x,'ok'),admit=n(x,'clock_detected'),
                         member=sum(member(v) for v in y),pointer=sum(read(v) for v in y),forced=n(y,'ok')))
    for t in [3,6]:
        a=select(rows('dimensions'),'T',t)
        assert len(a)==len(set(x['seed'] for x in a))==128
        d['dim'+str(t)]={k:stat(a,k) for k in ['all_columns','max_column','test_error','unitary']}
        assert all(max(float(x[k]) for k in ['test_error','max_column','unitary'])<1e-11 for x in a)
    return d
if __name__=='__main__':
    if (root/'main').exists():generate()
    d=summary();(root/'summary.json').write_text(json.dumps(d,indent=2))
    print('Exact cases',d['main']['success'],d['contest']['success'],'decoy and scrambled passes',d['contest']['false'],d['contest']['scrambled'])
    print('Held-out minimum',d['contest']['min_F'][0],d['main']['min_F'][0])
    print('eps, factors, strict, admitted, member, pointer, forced')
    for a in ['mixed','history']:
        for v in d[a]:print(a,*v.values())
