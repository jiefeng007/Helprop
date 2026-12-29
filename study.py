"""CPU-only analysis. All errors in percent, all time in CPU seconds."""
from pathlib import Path
import csv, json, zipfile, hashlib
import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from simulation import SOURCE,storage,load,write,sha
from reconstruct import centers,physical_support,METHODS,normalize,hist,fold,spectra,reconstruct,parents,virtual
from design import schedules,NAMES

def table(path,rows):
    if not rows:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def pilot_report(root,c,pts,e):
    from run import choose
    reports=[]
    for pol in (1,-1):
        for point in pts:
            if point['role']!='train': continue
            rows,cpu=checked(root,c,point,pol,'pilot')
            if rows is None:continue
            got=np.array(list(map(len,rows)))
            expect=schedules(c,e)['n400_s16']
            if np.any(got<expect):continue
            ids=np.flatnonzero(got)
            seconds=np.interp(e,e[ids],cpu[ids]/got[ids])
            plans=schedules(c,e)
            plans['adaptive']=choose(root,c,e,point,pol)[0]
            for key,alloc in plans.items():
                reports.append(dict(point=point['id'],polarity=pol,policy=key,
                    region=point['region'],rows=np.count_nonzero(alloc),particles=alloc.sum(),
                    pilot_cpu_s=cpu.sum(),estimated_cpu_h=(seconds@alloc)/3600))
    table(root/'pilot_cost.csv',reports)
    print('Pilot cost records:',len(reports))

def checked(root,c,p,pol,stream):
    path=storage(root,pol,p,stream)
    return load(path,c,p,pol,stream) if path.exists() else (None,None)

def errors(result,truth,mask):
    v=100*(result[:,mask]/truth[:,mask]-1)
    return (v.mean(1),np.percentile(abs(v),95,axis=1),abs(v).max(1),(abs(v)>=1).mean(1))

def event_reference(rows,e,specs):
    """Fold individual shifts before histogramming to expose discretization bias."""
    from reconstruct import weights
    count=min(map(len,rows))
    flux=np.empty((len(specs),len(e)))
    se=np.empty_like(flux)
    for i,row in enumerate(rows):
        shifts=np.ma.compressed(row[:count])
        if len(shifts)<2: raise ValueError(f'insufficient valid reference events at row {i}')
        for j,s in enumerate(specs):
            w=weights(e[i:i+1],shifts,s)[0]
            flux[j,i]=w.mean()
            se[j,i]=100*w.std(ddof=1)/(len(w)**.5*flux[j,i])
    return flux,se

def shapes(m,ref,step,first,ref_first):
    peak=np.mean(abs(m.argmax(1)+first-ref.argmax(1)-ref_first))*step
    def width(x):
        t=np.arange(x.shape[1])*step
        return np.sqrt(np.maximum(0,x@(t*t)-(x@t)**2))
    tail=np.argmax(np.cumsum(ref,axis=1)>=.99,axis=1)
    def mass(x,origin):return (x*(np.arange(x.shape[1])+origin>tail[:,None]+ref_first)).sum(1)
    return peak,np.mean(abs(width(m)-width(ref))),np.mean(abs(mass(m,first)-mass(ref,ref_first)))

def sensitivity(folder,points,features):
    if len(features)<2:return
    u=np.array([p['u'] for p in points])
    x=2*u-1
    labels=NAMES+[a+'*'+b for i,a in enumerate(NAMES) for b in NAMES[i+1:]]
    X=np.stack([*x.T,*[x[:,i]*x[:,j] for i in range(5) for j in range(i+1,5)]],1)
    X-=X.mean(0)
    y=np.array(features)
    beta=np.linalg.solve(X.T@X+.01*np.eye(X.shape[1]),X.T@(y-y.mean(0)))
    table(folder/'sensitivity.csv',[dict(term=k,rms_log_flux_effect=np.mean(v**2)**.5,
         design_rank=np.linalg.matrix_rank(X),points=len(u)) for k,v in zip(labels,beta)])

def analyze(root,c,pts,e,method,res,policy):
    plans=schedules(c,e)
    step=c['delta_step']
    for pol in [1,-1]:
        folder=root/'analysis'/f'{pol:+d}'/policy/method
        folder.mkdir(parents=True,exist_ok=True)
        specs=list(spectra(SOURCE,pol))
        summary=[];features=[];points=[];timing=[];index=[]
        for p in pts:
            rows,cpu=checked(root,c,p,pol,'measurement')
            if rows is None:continue
            got=np.array(list(map(len,rows)))
            if policy=='adaptive':
                from run import choose
                target=choose(root,c,e,p,pol)[0]
            else:target=plans[policy]
            if np.any(got<target):
                print('Incomplete',pol,p['id'],flush=True)
                continue
            base=dict(point=p['id'],role=p['role'],region=p['region'],polarity=pol)
            ref,_=checked(root,c,p,pol,'reference')
            repeat,_=checked(root,c,p,pol,'repeat')
            reference=ref is not None and min(map(len,ref))>=min(c['reference_particles'],c['screen_reference'])
            if reference:
                min_ref=min(map(len,ref))
                rc,rn,ref_first=hist(ref,np.full(len(e),min(map(len,ref))),step)
                truth=normalize(rc)
                tf,tse=event_reference(ref,e,specs)
                binned,_=fold(e,step,truth,specs,first=ref_first)
                bin_error=100*np.max(abs(binned/tf-1),axis=1)
                write(folder/f"reference_{p['id']:05d}.npz",theta=p['theta'],counts=rc,valid=rn,
                      attempted=min(map(len,ref)),flux=tf,se_pct=tse,etoa_grid=e,
                      axis_kind="DELTA",first_bin=ref_first,elis_grid=centers(ref_first,truth.shape[1],step),lis=[s[0] for s in specs])
                del ref
            compare=dict(plans) if reference and p['role']=='train' else {}
            compare[policy]=target
            for key,alloc in compare.items():
                if np.any(got<alloc):continue
                counts,n,first=hist(rows,alloc,step)
                real=alloc>0
                for kind in (METHODS if reference and p['role']=='train' and not real.all() else [method]):
                    m=physical_support(e,reconstruct(e,counts,kind),first,step)
                    f,se=fold(e,step,m,specs,n,first=first)
                    seconds=float(np.sum(cpu*alloc/np.maximum(got,1)))
                    if key==policy and kind==method:
                        file=folder/f"point_{p['id']:05d}.npz"
                        write(file,theta=p['theta'],param_names=NAMES,axis_kind='DELTA',etoa_grid=e,
                              first_bin=first,elis_grid=centers(first,m.shape[1],step),matrices=m,counts=counts,
                              attempted=alloc,valid=n,failed=alloc-n,simulated=real,role=p['role'],
                              cpu_seconds=cpu,generated=got,se_pct=se,flux=f,lis=[s[0] for s in specs])
                        index.append(dict(**base,file=file.name,columns=m.shape[1],first_bin=first))
                        if p['role']=='train':
                            features.append(np.log(f).ravel());points.append(p)
                        for lo,hi in zip([0,1,3,10,30],[1,3,10,30,np.inf]):
                            region=(e>=lo)&(e<hi)&real
                            if region.any():
                                band=(e>=lo)&(e<hi)
                                band_err=100*(f[:,band]/tf[:,band]-1) if reference else None
                                timing.append(dict(**base,lower=lo,upper=hi,rows=region.sum(),
                                    bias_pct=None if not reference else band_err.mean(),
                                    max_pct=None if not reference else abs(band_err).max(),
                                    attempted=alloc[region].sum(),failed=(alloc-n)[region].sum(),
                                    estimated_cpu_s=(cpu[region]*alloc[region]/got[region]).sum(),
                                    max_se_pct=se[:,region].max()))
                    if not reference:continue
                    peak,width,tail=shapes(m,truth,step,first,ref_first)
                    gap=~real
                    # Interpolate high-statistics anchors alone to distinguish
                    # curvature bias from low-statistics anchor fluctuations.
                    bias=np.zeros(len(specs))
                    if gap.any():
                        oracle=reconstruct(e,rc*real[:,None],kind)
                        of,_=fold(e,step,physical_support(e,oracle,ref_first,step),specs,first=ref_first)
                        bias=errors(of,binned,gap)[2]
                    spread=lag=np.full(len(specs),np.nan)
                    if repeat is not None and np.all(np.array(list(map(len,repeat)))>=alloc):
                        rep_counts,_,rep_first=hist(repeat,alloc,step)
                        other=physical_support(e,reconstruct(e,rep_counts,kind),rep_first,step)
                        rf,_=fold(e,step,other,specs,first=rep_first)
                        diff=100*(rf-f)/tf/np.sqrt(2)
                        spread=np.sqrt(np.mean(diff**2,axis=1))
                        lag=np.array([np.corrcoef(v[1:],v[:-1])[0,1] if v.std()>0 else 0 for v in diff])
                    mean,p95,worst,fail=errors(f,tf,np.ones(len(e),bool))
                    for j,s in enumerate(specs):
                        resolved=rn.min()>1 and tse[j].max()<=c['reference_target_pct'] and min_ref>=c['reference_particles']
                        summary.append(dict(**base,policy=key,method=kind,lis=s[0],particles=alloc.sum(),
                            reference_count=min_ref,estimated_cpu_s=seconds,bias_pct=mean[j],p95_pct=p95[j],max_pct=worst[j],
                            failure_fraction=fail[j],max_reference_se=tse[j].max(),resolved=resolved,
                            passes=resolved and worst[j]<1 and bias[j]<.2,
                            interpolation_max_pct=bias[j],binning_max_pct=bin_error[j],
                            replicate_rms_pct=spread[j],noise_lag1=lag[j],
                            mean_peak_shift=peak,mean_width_error=width,mean_tail_error=tail))
            print('Analyzed',pol,p['id'],flush=True)
        if index:
            table(folder/'points.csv',index)
            table(folder/'accuracy.csv',summary)
            table(folder/'bands.csv',timing)
            sensitivity(folder,points,features)
            left,width=union_grid(index)
            (folder/'grid.json').write_text(json.dumps(dict(delta_step=step,first_bin=left,width=width,
                padding='zeros on both sides, aligned by first_bin',complete=len(index)==len(pts))))
            print(folder,'points',len(index),'comparisons',len(summary))
        else:
            print('No complete measurement points for',pol,policy)

def union_grid(records):
    first=min(int(r['first_bin']) for r in records)
    end=max(int(r['first_bin'])+int(r['columns']) for r in records)
    return first,end-first


def generate_virtual(root,c,pts,e,method,res,policy):
    step=c['delta_step']
    for pol in [1,-1]:
        folder=root/'analysis'/f'{pol:+d}'/policy/method
        if not (folder/'points.csv').exists():continue
        with (folder/'points.csv').open() as stream:records=list(csv.DictReader(stream))
        train=[r for r in records if r['role'] in ('train','adaptive')]
        if len(train)<6:raise ValueError('Need at least six real training points')
        u=np.array([pts[int(r['point'])]['u'] for r in train])
        tri=Delaunay(u)
        first,width=union_grid(train)
        specs=list(spectra(SOURCE,pol))
        queries=[]
        for p in pts:
            if p['role'] not in ('validation','test'):continue
            rows,_=checked(root,c,p,pol,'reference')
            if rows is None or min(map(len,rows))<c['reference_particles']:continue
            tf,se=event_reference(rows,e,specs)
            queries.append((p['role'],p['id'],np.array(p['u']),tf,se.max()))
        rng=np.random.default_rng(c['design_seed']+123)
        for i in range(int(c['virtual_ratio']*len(train))):
            center=rng.choice(u)
            idx=np.argsort(np.linalg.norm(u-center,axis=1))[:6]
            queries.append(('virtual',i,rng.dirichlet(np.ones(6))@u[idx],None,None))
        folder_v=folder/'virtual'
        folder_v.mkdir(exist_ok=True)
        audit=[]
        for role,i,q,tf,se in queries:
            for kind in ['simplex','quadratic','wasserstein']:
                item=parents(u,q,kind,tri)
                if item is None:
                    audit.append(dict(role=role,index=i,method=kind,distance=None,max_pct=None,status='unsupported'))
                    continue
                ids,w=item
                if (len(ids)+6)*len(e)*width*8>res['memory_mb']*2**20:
                    raise MemoryError('Increase memory_mb or reduce the design grid')
                mats=np.zeros((len(ids),len(e),width))
                for j,k in enumerate(ids):
                    with np.load(folder/train[k]['file']) as f:
                        m=f['matrices']
                        offset=int(train[k]['first_bin'])-first
                        if not np.allclose(f['elis_grid'],centers(first+offset,m.shape[1],step)):
                            raise ValueError("parent DELTA axis mismatch")
                        mats[j,:,offset:offset+m.shape[1]]=m
                result=physical_support(e,virtual(mats,w,kind),first,step)
                del mats
                distance=float(np.linalg.norm(u[ids]-q,axis=1).max())
                if tf is not None:
                    flux,_=fold(e,step,result,specs,first=first)
                    worst=float(np.max(abs(flux/tf-1))*100)
                    status='unresolved' if se>c['reference_target_pct'] else 'pass' if worst<.3 else 'fail'
                    audit.append(dict(role=role,index=i,method=kind,distance=distance,max_pct=worst,status=status))
                else:
                    bounds=np.array([c['ranges'][k] for k in NAMES],float)
                    bounds[0]=np.log10(bounds[0])
                    theta=bounds[:,0]+q*np.diff(bounds).ravel()
                    theta[0]=10**theta[0]
                    support=[r for r in audit if r['role']=='validation' and r['method']==kind and r['status'] in ('pass','fail') and r['distance']>=distance]
                    write(folder_v/f'{kind}_{i:05d}.npz',theta=theta,matrices=result,parents=[int(train[k]['point']) for k in ids],
                          weights=w,method=kind,distance=distance,role='virtual',validation_support=len(support),
                          reliability=np.mean([r['status']=='pass' for r in support]) if support else np.nan,
                          etoa_grid=e,first_bin=first,elis_grid=centers(first,width,step),axis_kind='DELTA',param_names=NAMES)
        table(folder/'virtual_audit.csv',audit)

def export(root,res):
    dest=root.parent/(root.name+'_export')
    dest.mkdir(exist_ok=True)
    files=sorted(f for f in root.rglob('*') if f.is_file() and f.suffix in ('.npz','.json','.csv','.md'))
    manifest={f.relative_to(root).as_posix():sha(f) for f in files}
    key=hashlib.sha256(json.dumps([manifest,res['export_mb']],sort_keys=True).encode()).hexdigest()[:12]
    groups=[];size=0
    for f in files:
        n=f.stat().st_size
        if not groups or size+n>res['export_mb']*2**20:groups.append([]);size=0
        groups[-1].append(f)
        size+=n
    parts={}
    for i,group in enumerate(groups):
        path=dest/f'{key}_{i:04d}.zip'
        if not path.exists():
            tmp=path.with_suffix('.tmp')
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
                for f in group:z.write(f,f.relative_to(root).as_posix())
            tmp.replace(path)
        with zipfile.ZipFile(path) as z:
            if set(z.namelist())!={f.relative_to(root).as_posix() for f in group}:raise ValueError('inconsistent export')
            for name in z.namelist():
                with z.open(name) as stream:
                    h=hashlib.sha256()
                    for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
                    if h.hexdigest()!=manifest[name]:raise ValueError(name)
        parts[path.name]=sha(path)
    (dest/f'{key}.json').write_text(json.dumps(dict(parts=parts,files=manifest),indent=2))
    print('Verified',dest,key)
