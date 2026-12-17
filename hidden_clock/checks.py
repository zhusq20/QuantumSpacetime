from pathlib import Path
import csv, json
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def merge():
    root=Path('results')
    scores=sorted([x for i in range(8) for x in read(root/'spectral'/f'scores{i}.csv')],key=lambda x:x['case'])
    with (root/'spectrum.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=scores[0]);w.writeheader();w.writerows(scores)
def check():
    root=Path('results')
    scores,rows,ranks,out,dbl=[read(root/(k+'.csv')) for k in ['spectrum','eval','rank','out_of_sample','two_clocks']]
    for group in [scores,rows,ranks,out]:
        assert len(group)==len(set(x['case'] for x in group))==424
        assert {x['case'] for x in group}=={x['case'] for x in scores}
    assert len(dbl)==len(set(d['case'] for d in dbl))==272
    print('complete spectrum',sum(all(int(s[k]) for k in ['clock','time','graph']) for s in scores))
    print('min test',min(float(s['test_min']) for s in scores),'max residual',max(float(s['residual']) for s in scores))
    print('matched rank',sum(x['rank']==x['needed'] for x in ranks),
          'negative rejected',sum(int(x['unsynced_rank'])>int(x['needed']) for x in ranks))
    for k in ['exact','100000','10000']:
        print(k,[sum(int(x[v+k]) for x in rows) for v in ['clock_','magnitude_'] if v+k in rows[0]],
              [sum(int(x['pair_'+k+'_'+v]) for x in rows) for v in ['time','graph','all']])
    print('two clocks',sum(int(x['both_graphs']) for x in dbl),'A only',sum(int(x['after']) for x in dbl))
    assert all(int(x['both_graphs']) and int(x['after']) and float(x['worst'])>1-1e-9 and float(x['last_B'])<1e-9 for x in dbl)
    assert all(int(x['clock']) and int(x['time']) and int(x['graph']) and float(x['test_min'])>1-1e-9 for x in scores)
if __name__=='__main__':
    if Path('results/spectral/scores0.csv').exists():merge()
    check()
