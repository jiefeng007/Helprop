"""Probability-preserving energy and parameter interpolation."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist

METHODS=('linear','pchip','wasserstein')

def normalize(x):
    x=np.maximum(x,0)
    s=x.sum(-1,keepdims=True)
    if not np.isfinite(s).all() or np.any(s<=0):raise ValueError("empty or invalid probability row")
    return x/s

def hist(rows,target,step):
    """Return counts, valid counts and the signed integer index of column zero."""
    if not np.isfinite(step) or step<=0:raise ValueError("need positive delta step")
    valid=np.zeros(len(target),int)
    indices={}
    for i in np.flatnonzero(target):
        if target[i]>len(rows[i]):raise ValueError(f"insufficient particles in row {i}")
        x=np.ma.compressed(rows[i][:target[i]])
        if not np.isfinite(x).all():raise ValueError(f"nonfinite shift in row {i}")
        ix=np.floor(x/step).astype(np.int64)
        if not len(ix):raise ValueError(f"no valid events in row {i}")
        indices[i]=ix
        valid[i]=len(ix)
    if not indices:raise ValueError("empty allocation")
    first=int(min(v.min() for v in indices.values()))
    width=int(max(v.max() for v in indices.values()))-first+1
    counts=np.zeros((len(target),width),dtype=np.int32)
    for i,ix in indices.items():counts[i]=np.bincount(ix-first,minlength=width)
    return counts,valid,first


def centers(first,width,step):
    return (first+np.arange(width)+.5)*step


def physical_support(e,mat,first,step):
    # Cells wholly below E_exit = 0 can acquire mass from interpolation only.
    upper=(first+np.arange(mat.shape[1])+1)*step
    if e.min()+upper[0]>0:return mat
    return normalize(np.where(e[:,None]+upper>0,mat,0.))

def transport(rows,w):
    # Exact discrete 1-D Wasserstein barycenter, deposited linearly on the DELTA grid.
    cdf=np.minimum(np.cumsum(rows,axis=1),1)
    cdf[:,-1]=1
    edges=np.unique(np.r_[0,cdf.ravel()])
    mid=(edges[1:]+edges[:-1])/2
    location=sum(v*np.searchsorted(c,mid) for c,v in zip(cdf,w))
    location=np.clip(location,0,rows.shape[1]-1)
    i=location.astype(int)
    f=location-i
    mass=np.diff(edges)
    return (np.bincount(i,weights=mass*(1-f),minlength=rows.shape[1])+
            np.bincount(np.minimum(i+1,rows.shape[1]-1),weights=mass*f,minlength=rows.shape[1]))

def reconstruct(e,counts,method):
    ids=np.flatnonzero(counts.sum(1))
    if len(ids)<2 or ids[0]!=0 or ids[-1]!=len(e)-1:raise ValueError("simulate both endpoints")
    a=normalize(counts[ids])
    if method=='pchip':
        result=normalize(PchipInterpolator(e[ids],a,axis=0)(e))
    else:
        result=np.zeros_like(counts,dtype=float)
        for j in range(len(ids)-1):
            l,r=ids[j:j+2]
            if r-l<=1:continue
            f=(e[l+1:r]-e[l])/(e[r]-e[l])
            if method=='linear':result[l+1:r]=a[j]+f[:,None]*(a[j+1]-a[j])
            elif method=='wasserstein':
                for i,t in enumerate(f,l+1):result[i]=transport(a[j:j+2],[1-t,t])
            else:raise ValueError(method)
    result[ids]=a
    return normalize(result)

def spectra(root,pol):
    data=np.loadtxt(root/'solar_inputs/LIS.csv',delimiter=',',skiprows=1)
    for label,col in [('proton',1),('antiproton',2)]:
        yield label,data[:,0],data[:,col]
        for slope in [-.15,.15]:
            yield label+str(slope),data[:,0],data[:,col]*(data[:,0]/3)**slope
        for source in ['reference','zhu']:
            path=root/'solar_inputs'/f'{label}_{source}.txt'
            if path.exists():
                x,y=np.loadtxt(path,usecols=(0,1),unpack=True)
                yield label+'_'+source,x,y

def weights(e,delta,spec):
    t=e[:,None]+delta
    if not np.isfinite(t).all() or np.any(t<=0):raise ValueError('nonpositive or nonfinite exit energy')
    return energy_weights(e,t,spec)


def energy_weights(e,t,spec):
    _,x,y=spec
    if np.any(y<=0) or np.any(x<=0) or np.any(np.diff(x)<=0):raise ValueError("invalid LIS")
    u=np.log(t)
    a,b=np.log(x),np.log(y)
    k=np.clip(np.searchsorted(a,u),1,len(a)-1)
    j=np.exp(b[k-1]+(u-a[k-1])*(b[k]-b[k-1])/(a[k]-a[k-1]))
    return j*(e*(e+1.876544))[:,None]/(t*(t+1.876544))

def fold(e,step,mat,specs,n=None,*,first):
    flux=[];noise=[]
    # Evaluate only positive energies. For a bin cut by E_exit=0 take
    # the midpoint of its positive portion, as in the C++ spectrum path.
    delta=centers(first,mat.shape[1],step)
    t=e[:,None]+delta
    upper=e[:,None]+(first+np.arange(mat.shape[1])+1)*step
    if np.any((upper<=0)&(mat!=0)):raise ValueError("mass outside physical support")
    t=np.where(upper<=0,e[:,None],np.where(t<step/2,upper/2,t))
    for s in specs:
        w=energy_weights(e,t,s)
        f=(mat*w).sum(1)
        flux.append(f)
        if n is not None:
            var=(mat*(w-f[:,None])**2).sum(1)
            noise.append(np.where(n>1,100*np.sqrt(var/np.maximum(1,n-1))/f,np.inf))
    return np.array(flux),np.array(noise)

def parents(u,query,kind,tri=None):
    if tri is None:tri=Delaunay(u)
    cell=tri.find_simplex(query)
    if cell<0:return None
    if kind=='quadratic':
        if len(u)<21:return None
        dist=cdist(query[None,:],u)[0]
        ids=np.argsort(dist)[:32]
        h=u[ids]-query
        i,j=np.triu_indices(5)
        X=np.c_[np.ones(len(ids)),h,h[:,i]*h[:,j]]
        w=np.exp(-(dist[ids]/dist[ids[-1]])**2)
        reg=np.diag([0]+[1e-5]*5+[1e-3]*15)
        return ids,np.linalg.solve(X.T@(w[:,None]*X)+reg,X.T*w)[0]
    tr=tri.transform[cell]
    w=tr[:5]@(query-tr[5])
    return tri.simplices[cell],normalize(np.r_[w,1-w.sum()])

def virtual(mats,w,kind):
    if kind=='wasserstein':
        return normalize(np.stack([transport(mats[:,i],w) for i in range(mats.shape[1])]))
    return normalize(np.tensordot(w,mats,axes=1))
