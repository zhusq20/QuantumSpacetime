import torch as t
import numpy as np
def reduce_one(y,ds,i):
    # One pure vector per column. The last coordinate is the sample index.
    x=y.reshape(*ds,-1).movedim((i,len(ds)),(1,0)).reshape(y.shape[1],ds[i],-1)
    return x@x.mH
def reduced(A,ds,keep):
    # Normalized partial trace of an operator.
    rest=[k for k in range(len(ds)) if k not in keep]
    ix=list(keep)+rest;n=len(ds);d=int(np.prod([ds[k] for k in keep]))
    a=A.reshape(*ds,*ds).permute(ix+[i+n for i in ix]).reshape(d,-1,d,A.shape[0]//d)
    return a.diagonal(dim1=1,dim2=3).mean(-1)
def order_rows(ds,order):
    return np.arange(int(np.prod(ds))).reshape(ds).transpose(order).reshape(-1)
