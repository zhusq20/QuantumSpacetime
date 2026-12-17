import numpy as np
from source import reference

def truth(z,ids,ax):
    N=len(z['order']); n=len(z['J'])
    order=z['order']
    ref=reference(z)
    assert np.array_equal(ids,np.flatnonzero(order>=n))
    a=np.arange(1<<len(ids))
    code=np.zeros_like(a)
    for k,i in enumerate(ids):
        flip=int(np.dot(ax[i],ref[i,:,2])<0)
        code|=(((a>>k)&1)^flip)<<(order[i]-n)
    m=np.flatnonzero(order<n)
    y=order[m]
    return z['tau'][code],z['J'][np.ix_(y,y)],z['h'][y],ref[m]
