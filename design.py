"""Deterministic designs, allocation policies and independent seed addresses."""
import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist

NAMES = ['D0','indexA','indexB','B0','angle']
ROLES = ['train','validation','test','adaptive']
STREAMS = ['pilot','measurement','repeat','reference']

def seed(campaign, polarity, point, stream, row, offset=0):
    # All fields below are immutable. Keep v1 in [2^60, 2^61).
    code = 0
    for value, bits in [(campaign,8),(int(polarity<0),1),(point,17),
                        (STREAMS.index(stream),2),(row,12),(offset,20)]:
        if not 0 <= value < (1<<bits):
            raise ValueError("seed field outside reserved range")
        code = (code<<bits) + int(value)
    return (1<<60)+code

def design(c):
    bounds = np.array([c['ranges'][k] for k in NAMES],float)
    bounds[0] = np.log10(bounds[0])
    pts=[]
    for j,role in enumerate(ROLES):
        n = c[role] if j<3 else c['adaptive_points']
        if n==0: continue
        sob = qmc.Sobol(5,scramble=True,seed=c['design_seed']+j)
        unit = sob.random_base2(int(np.ceil(np.log2(n))))[:n]
        for i,u in enumerate(unit):
            region='global'
            if i < int(n*c['targeted_fraction']):
                region='fit'
                low,high=np.array([[-1.2,-.3],[.2,1.4],[.8,2.4],[3,5],[4,36]]).T
                u=(low+u*(high-low)-bounds[:,0])/np.diff(bounds).ravel()
            elif i==n-1 and n>=4:
                region='edge'
                u[(i+j)%5]=.001 if j%2==0 else .999
            if np.any((u<0)|(u>1)):raise ValueError("fitted region outside domain")
            theta=bounds[:,0]+u*np.diff(bounds).ravel()
            theta[0]=10**theta[0]
            pts.append(dict(id=len(pts),role=role,region=region,u=u.tolist(),theta=theta.tolist()))
    # Reserve interpolation checks inside the training hull, using positions only.
    train=np.array([p['u'] for p in pts if p['role']=='train'])
    rng=np.random.default_rng(c['design_seed']+77)
    for role in ('validation','test'):
        subset=[p for p in pts if p['role']==role]
        for p in subset[-1-len(subset)//4:-1]:
            ids=np.argsort(np.linalg.norm(train-p['u'],axis=1))[:6]
            u=rng.dirichlet(np.ones(len(ids)))@train[ids]
            theta=bounds[:,0]+u*np.diff(bounds).ravel()
            theta[0]=10**theta[0]
            p.update(u=u.tolist(),theta=theta.tolist(),region='interior')
    if len(set(tuple(p['u']) for p in pts))!=len(pts):raise ValueError("duplicate design")
    return pts

def schedules(c,e):
    i=np.arange(len(e))
    def periodic(step,n):
        return np.where((i%step==0)|(i==len(e)-1),n,0)
    plans={'dense400':periodic(1,400),'sparse800':periodic(2,800),
           'sparse1600':periodic(4,1600),'sparse3200':periodic(8,3200),
           'sparse6400':periodic(16,6400),'anchor':200+periodic(8,1600),
           'alternating':np.where(i%2==0,600,200)}
    mix=np.zeros(len(e),int)
    dense=mix.copy()
    left=0
    for limit,step,n in c['bands']:
        stop=np.searchsorted(e,limit,side='right')
        if step<1 or n<1:raise ValueError("bad band")
        if stop>left:
            mix[left:stop:step]=n
            mix[stop-1]=n
            dense[left:stop]=n
        left=stop
    if left!=len(e):raise ValueError("bands do not cover grid")
    plans.update(mixed=mix,energy=dense)
    for n in c['particles']:
        for stride in c['strides']:
            plans[f'n{n}_s{stride}']=periodic(stride,n)
    for key,values in c.get('custom_policies',{}).items():
        if not key.isidentifier() or key in plans or key=='adaptive':
            raise ValueError('invalid custom policy name')
        v=np.asarray(values)
        if v.shape!=e.shape or v.dtype.kind not in 'iu' or v.min()<0 or v.max()>=2**20 or min(v[0],v[-1])<=0:
            raise ValueError('provide one count per grid row and simulate both endpoints')
        plans[key]=v
    return plans

def adaptive(c,e,error,noise):
    # Start with the widest acceptable gaps. Force real rows at high curvature.
    target=np.zeros(len(e),int)
    steps=np.array(c['particles'])
    idx=np.unique(np.r_[0,len(e)-1,np.where(error>.2)[0],np.arange(0,len(e),max(c['strides']))])
    required=np.maximum(200,400*(noise/.3)**2)
    target[idx]=steps[np.minimum(np.searchsorted(steps,required[idx]),len(steps)-1)]
    return target

def refinement_order(pts,features):
    train=[p for p in pts if p['role']=='train']
    pool=[p for p in pts if p['role']=='adaptive']
    if not pool:return []
    d=cdist([p['u'] for p in pool],[p['u'] for p in train])
    nn=np.argsort(d,axis=1)[:,:6]
    score=np.std(features[nn],axis=1).mean(axis=1)*d.min(axis=1)
    return [pool[i]['id'] for i in np.argsort(-score)]
