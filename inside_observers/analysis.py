"""Reconstruct every reported percentage from archived quantum probabilities on CPU."""
import numpy as np
import csv,json
from pathlib import Path
from itertools import product
root=Path('results')
def write(name,rows):
    with (root/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_data(tag,keys=None):
    chunks=[]
    for i in range(8):
        with np.load(root/tag/f'{i}.npz') as a:chunks.append({k:a[k] for k in (keys or list(a))})
    return {k:np.concatenate([a[k] for a in chunks]) if k!='rounds' else chunks[0][k] for k in chunks[0]}
def get_rows(path):
    rows=[]
    for i in range(8):
        with open(root/path/f'{i}.csv') as f:rows.extend(csv.DictReader(f))
    return rows
def check(a,d,rows):
    circ=load_data('circuit')
    assert len(set(d['case']))==len(rows)==1184
    for keys in [a['case'],circ['case'],[v['case'] for v in rows]]:
        assert np.array_equal(keys,d['case'])
    assert abs(d['joint'].sum((-1,-2))-1).max()<1e-11 and circ['diff'].max()<1e-11
    pp=d['joint'][...,0,0]+d['joint'][...,1,1]
    assert abs(pp-(.5+d['delta'][:,:,None]*np.array([1.,-1.]))).max()<1e-11
    for k,x in a.items():
        if x.ndim==4:
            assert abs(x.sum(-1)-1).max()<1e-10
            assert abs(x-x[:,:,::-1,::-1]).max()<1e-10
    assert abs(a['q50']-a['solo']).max()<1e-10
    return float(circ['diff'].max())
def net():
    rows=[];lines=[]
    for n in [3,4,6,8,10,12,16,20,22,24]:
        a=np.concatenate([np.load(root/'network'/f'{n}_{i}.npz')['stats'] for i in range(8)])
        assert abs(a[:,:,0]-1).max()<1e-9 and abs(a[:,:,3]-.5).max()<1e-10
        assert abs(a[:,:,4]-a[:,:,5]).max()<1e-11
        b=a[1:,1:]
        p=b[...,4:].sum(-1)
        rows.append(dict(n=n,replicas=len(b),near=b[...,1].mean(),far=b[...,2].mean(),
                    mean=p.mean(),se=p.mean(1).std(ddof=1)/np.sqrt(len(p)),
                    peak_of_mean=p.mean(0).max(),peak_tick=p.mean(0).argmax()+1,
                    unbiased=2.**(1-n),equal_links_peak=(a[0,1:,4:]).sum(-1).max()))
        for i,z in enumerate(a[1:].mean(0)):
            lines.append(dict(n=n,tick=i,near=z[1],far=z[2],allA=z[5],allB=z[4],all=z[4]+z[5],
                uniform=a[0,i,4:].sum()))
    write('network_summary',rows);write('network_ticks',lines)
    return rows,lines
def memory(a,d):
    b=np.arange(8)[:,None]>>np.arange(3)&1
    same=(b[:,None,:]==b[None,:,:]).astype(float)
    # Unseen intervention backgrounds and readout axes. Each test uses a new time offset.
    risk=(d['signalP'][:,:,0]-d['signalP'][:,:,1])**2
    delta2=risk.mean(-1)
    new=np.char.startswith(d['case'],'new_')
    masks={'all':np.ones_like(new),'original':~new,'new':new}
    assert new.sum()==1024
    hs={'shared':[0,7],'independent':list(range(8)),'split':list(range(1,7))}
    metrics={};table=[];cases=[]
    for mode,X in a.items():
        if X.ndim!=4:continue
        chance=np.einsum('nrhv,hvi->nrhi',X,same,optimize=True)
        exact=X.diagonal(axis1=2,axis2=3)
        align=X[:,:,:,[0,7]].sum(-1)
        for group,sel in hs.items():
            loc=chance[:,:,sel].mean(2)
            # Excess Brier risk of a hard frame choice over the correct probability forecast.
            summary=dict(match=loc.mean(2),agree=align[:,:,sel].mean(2),all_correct=exact[:,:,sel].mean(2),
                       regret=((1-loc)*delta2[:,None,:]).mean(2))
            if group=='shared':
                summary['wrong_agree']=summary['agree']-summary['all_correct']
            else: summary['wrong_agree']=np.zeros_like(summary['match'])+np.nan
            metrics[group,mode]=summary
            for name,mask in masks.items():
                for j,n in enumerate(a['rounds']):
                    rr={k:v[mask,j].mean() for k,v in summary.items()}
                    table.append(dict(group=group,mode=mode,cohort=name,n=n,**rr,
                        fraction_random_risk=rr['regret']/(.5*delta2[mask].mean())))
            j=list(a['rounds']).index(127)
            if mode in ['solo','ring']:
                for i,key in enumerate(d['case']):
                    cases.append(dict(case=key,group=group,mode=mode,**{k:x[i,j] for k,x in summary.items()}))
    write('memory',table);write('by_system_127',cases)
    # Paired bootstrap over networks, preserving all observer and intervention correlations.
    rng=np.random.default_rng(721540)
    rows=[]
    j=list(a['rounds']).index(127)
    for name,mask in masks.items():
        ix=rng.integers(mask.sum(),size=(2000,mask.sum()))
        for group in hs:
            for k in ['match','agree','regret','all_correct']:
                x=metrics[group,'ring'][k][mask,j]-metrics[group,'solo'][k][mask,j]
                y=x[ix].mean(1)
                rows.append(dict(cohort=name,group=group,metric=k,change=x.mean(),lo=np.quantile(y,.025),hi=np.quantile(y,.975)))
    write('changes_127',rows)
    # Joint distribution with a time-independent, unbiased interaction among three internal switches.
    # Exact, analytic three-site calculation checked by diagonalizing the 8 x 8 Hamiltonian.
    J=1.;idx=np.arange(8);spin=1-2*b
    M=np.diag(-(spin*np.roll(spin,1,axis=1)).sum(1)).astype(float)
    for i in range(3):M[idx,idx^(1<<i)]=-1.
    w,U=np.linalg.eigh(M)
    rows=[]
    for tick in range(65):
        theta=tick*np.pi/64
        psi=U@(np.exp(-1j*theta*w)*(U.T@np.ones(8)/np.sqrt(8)))
        p=abs(psi)**2
        assert abs(p[[0,7]].sum()-(.25+.75*np.sin(2*theta)**2))<1e-12
        assert abs(p-p[::-1]).max()<1e-12
        for mode in ['solo','ring','erase']:
            z=a[mode][:,j].mean(0)
            out=p@z
            rows.append(dict(tick=tick,mode=mode,source_agree=p[0]+p[7],source_coherence=2*abs(psi[0]*psi[7]),
                 all_A=out[7],all_B=out[0],agree=out[7]+out[0],match=(p[:,None]*z*same.mean(-1)).sum()))
    write('switches',rows)
    return dict(variance_gap=delta2.mean(),tests=risk.size,advantage=np.quantile(d['delta'],[0,.5,1]).tolist(),
           effect=[dict(n=int(n),do=float(a['ring_do'][:,k].mean())) for k,n in enumerate(a['rounds'])])
def recognition():
    data=get_rows('compatible')
    write('compatible',data)
    out=[]
    for n in [1,3,7,15,31,63,127,255]:
        a=[x for x in data if int(x['n'])==n]
        assert len(set(x['case'] for x in a))==len(a)==1184
        out.append(dict(n=n,**{k:np.mean([float(x[k]) for x in a]) for k in a[0] if k not in ['case','n']}))
    write('recognition',out)

def persistence():
    rows=[]
    for n in [3,4,6,8,10,12,16,20,22,24]:
        a=np.concatenate([np.load(root/'retention'/f'{n}_{i}.npz')['stats'] for i in range(8)])
        assert abs(a[:,:,0]-1).max()<1e-9
        b=a[1:]
        for t in range(65):
            rows.append(dict(n=n,lag=t,all_return=b[:,t,4].mean(),all_opposite=b[:,t,5].mean(),
                 individual_return=1-b[:,t,3].mean(),uninterrupted=np.cos(np.pi/64)**(2*n*t)))
    write('retention',rows)

def main():
    recognition();persistence()
    a=load_data('council');d=load_data('survey');r=get_rows('survey')
    err=check(a,d,r);write('survey',r)
    timing=get_rows('timing')
    assert np.array_equal([x['case'] for x in timing],d['case'])
    write('timing',timing)
    def stats(rows,fields):
        return {k:dict(min=float(x.min()),mean=float(x.mean()),max=float(x.max())) for k in fields
                for x in [np.array([float(v[k]) for v in rows])]}
    netrows,_=net()
    result=dict(num=len(r),circuit_max=err,network_count=sum(x['replicas'] for x in netrows),
        survey=stats(r,['passive','purity','eq_err','covariant_err','covariant_TV','port_err','marginal_err']),
        timing=stats(timing,['peak_after_A','peak_after_B','best_permutation','align','reverse','input_check']),
        memory=memory(a,d))
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    print('systems and trials',len(r),result['network_count'],result['memory']['tests'],'gate error',err)
    print('time alignment',result['timing']['best_permutation'])
    for x in csv.DictReader(open(root/'memory.csv')):
        if x['cohort']=='all' and x['n']=='127' and (x['mode'] in ['solo','ring'] or x['group']=='shared'):
            print(x['mode'],x['group'],*(round(float(x[n]),6) for n in ['match','agree','all_correct','fraction_random_risk']))
if __name__=='__main__':main()
