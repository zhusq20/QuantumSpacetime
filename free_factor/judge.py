"""Blind scoring. Align only equal-dimensional factors; never permute time except reversal."""
import numpy as np
import torch as t
from scipy.optimize import linear_sum_assignment
from infer import streams
from ops import order_rows

def alignment(X,ds,es):
    if sorted(ds)!=sorted(es):return None,0.
    # Normalized operator purity across each matched site cut. In the ideal case
    # the score is 1 exactly when subsystem algebras agree up to unitary bases.
    values=np.zeros((len(ds),len(es)))
    for i,j in zip(*np.where(np.equal.outer(ds,es))):
        m=ds[i]
        z=X.reshape(*ds,*es).movedim((i,len(ds)+j),(0,1)).reshape(m*m,-1)
        v=z@z.mH/len(X)
        values[i,j]=float(v.abs().square().sum())
    ii,jj=linear_sum_assignment(-values)
    return jj,values[ii,jj].min()
def assess(pred,tgt):
    ds=tgt['dims'];es=pred['dims']
    T=ds[0];M=len(tgt['frame'])//T
    X=tgt['frame'].mH@pred['frame']
    perm,minpurity=alignment(X,ds,es)
    out=dict(factor_score=minpurity,member=0,pointer=0.,graph=0,rev=-1,mean_F=0.,min_F=0.,
             still=0.,shift=0.,multibody=1.,strength_error=1.,ok=0)
    if perm is None or perm[0]!=0:return out
    out['member']=1
    L=X.reshape(T,M,T,M).permute(1,3,0,2)
    overlap=(tgt['basis'].mH@L@pred['basis']).abs().square().sum((0,1))/M
    da=float(t.diag(overlap).min());db=float(t.diag(overlap.flip(1)).min())
    out.update(pointer=max(da,db),rev=int(db>da))
    graph=np.zeros_like(pred['edges'])
    for i,j in tgt['edges']:graph[i,j]=graph[j,i]=True
    ix=perm[1:]-1
    eg=pred['edges'][np.ix_(ix,ix)]
    out['graph']=int(np.array_equal(eg,graph))
    a=streams(tgt['test'],pred['frame'],pred['basis'])
    a/=t.linalg.vector_norm(a,dim=1,keepdim=True)
    u=pred['U'];v=a[0];fs=[];sh=[];st=[]
    fidelity=lambda x,y:((x.conj()*y).sum(0)).abs().square()
    for j in range(1,T):
        v=u@v
        fs.append(fidelity(v,a[j]));sh.append(fidelity(v,a[j-1]));st.append(fidelity(a[0],a[j]))
    f=t.stack(fs)
    out.update(mean_F=float(f.mean()),min_F=float(f.min()),still=float(t.stack(st).mean()),shift=float(t.stack(sh).mean()))
    from ops import reduced
    sm=es[1:];H=pred['H']
    total=float(t.linalg.norm(H)**2/len(H))
    singles=sum(float(t.linalg.norm(reduced(H,sm,[i]))**2/d) for i,d in enumerate(sm))
    out['multibody']=abs(1-(singles+(pred['weights']**2).sum()/2)/total)
    # Compare invariant two-body strengths in the true vertex order.
    tr=tgt['H'];exact=[]
    for i,j in zip(*np.triu_indices(len(sm),1)):
        a1=reduced(tr,ds[1:],[i]);a2=reduced(tr,ds[1:],[j])
        both=reduced(tr,ds[1:],[i,j])
        f1=t.eye(len(a1),device=tr.device,dtype=tr.dtype)
        f2=t.eye(len(a2),device=tr.device,dtype=tr.dtype)
        exact.append(t.linalg.norm(both-t.kron(a1.contiguous(),f2)-t.kron(f1,a2.contiguous()))/np.sqrt(len(both)))
    gt=t.stack(exact).cpu().numpy()
    got=pred['weights'][np.ix_(ix,ix)][np.triu_indices(len(sm),1)]
    out['strength_error']=float(np.linalg.norm(gt-got)/np.linalg.norm(gt))
    out['ok']=int(out['member'] and minpurity>.99 and out['pointer']>.99 and out['graph'] and out['min_F']>.99)
    return out
