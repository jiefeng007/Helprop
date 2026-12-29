"""Raw DELTA events are authoritative. All partial work is saved outside the build."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, subprocess, tempfile, time
import numpy as np
from design import NAMES, seed

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT if (ROOT/'src').is_dir() else ROOT.parent
EXE=SOURCE/'HelProp'
LIB=SOURCE/'lib/libhelprop.so'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def write(path,**data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)

FORMAT = 'signed-v2'
VALID, NEGATIVE_RADIUS_LOSS, COMPRESSION_LOSS, CAPPED = 1, 2, 4, 8


def validate_events(energy, values, flags):
    """Preserve all signed shifts. Only bit zero controls inclusion."""
    if values.ndim != 1 or flags.shape != values.shape or flags.dtype.kind not in 'iu':
        raise ValueError('mismatched event values and flags')
    if np.any(flags < 0) or np.any(flags > 15):
        raise ValueError('invalid status bits')
    selected = (flags & VALID) != 0
    if not np.all(np.isfinite(values[selected])) or np.any(values[selected] <= -energy):
        raise ValueError('valid event requires finite positive exit energy')
    return np.ma.array(values, mask=~selected, copy=False)


def verify():
    listing=subprocess.check_output(['ldd',EXE],text=True)
    resolved=[s.split('=>')[1].split()[0] for s in listing.splitlines() if 'libhelprop.so =>' in s]
    if not resolved or Path(resolved[0]).resolve()!=LIB.resolve() or 'not found' in listing:
        raise RuntimeError(listing)
    helptext=subprocess.check_output([EXE,'--help'],text=True)
    if any(k not in helptext for k in ('--row-plan','--rin','--radial-cap',FORMAT)): raise RuntimeError('stale executable')
    return dict(exe=sha(EXE),library=sha(LIB))

def invoke(folder,c,point,pol,requests,threads):
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        plan=Path(temp)/'plan.csv'
        out=Path(temp)/'events'
        plan.write_text(''.join(f'{i},{n},{s}\n' for i,n,s in requests))
        cmd=[str(EXE),'--linear-bin=0','--rin=0.2','--A=1','--Z=1','--R0=1','--m=0',
             '--radial-cap='+c.get('radial_cap','off'),
             f'--polarity={pol}',f'--nthread={threads}','--etoa='+','.join(map(str,c['grid'])),
             f'--row-plan={plan}',*[f'--{k}={v:.17g}' for k,v in zip(NAMES,point['theta'])],str(out)]
        with (folder/'last.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows=[]
        e=np.linspace(*c['grid'])
        with out.open() as stream:
            for i,n,s in requests:
                # Zero-count rows launch no particles and emit no record.
                if n == 0:
                    continue
                fields=stream.readline().split()
                if len(fields)!=2*n+6 or fields[5]!=FORMAT or int(fields[0])!=i or int(fields[2])!=s or int(fields[3])!=n or not np.isclose(float(fields[1]),e[i],rtol=1e-11):
                    raise ValueError('row or seed mismatch')
                x=np.array(fields[6::2],float)
                flags=np.array(fields[7::2],np.int64)
                validate_events(e[i],x,flags)
                rows.append((x,flags.astype(np.uint8),float(fields[4])))
            if stream.read().strip():raise ValueError('unexpected rows')
        return rows

def storage(root,pol,point,stream):
    return root/'events'/f'{pol:+d}'/str(point['id'])/stream

def load(folder,c,point,pol,stream):
    e=np.linspace(*c['grid'])
    n=len(e)
    rows=[[] for i in range(n)]
    cpu=np.zeros(n)
    counts=np.zeros(n,int)
    for serial,f in enumerate(sorted(folder.glob('part*.npz'))):
        if f.name!=f'part{serial:08d}.npz':raise ValueError(f'Missing batch before {f}')
        with np.load(f) as data:
            if 'format' not in data or data['format'].item()!=FORMAT or 'flags' not in data:
                raise ValueError(f'Expected {FORMAT} event flags in {f}. Legacy -1 values are ambiguous.')
            events,flags=data['events'],data['flags']
            if events.shape!=flags.shape or events.ndim!=1:
                raise ValueError(f'Invalid event layout in {f}')
            if len(set(len(data[k]) for k in ('indices','sizes','first','seconds')))!=1 or np.any(np.diff(data['indices'])<=0):
                raise ValueError(f'Invalid row metadata in {f}')
            start=0
            for i,size,first,seconds in zip(data['indices'],data['sizes'],data['first'],data['seconds']):
                if not 0<=i<n or size<=0 or not (0<=seconds<np.inf):
                    raise ValueError(f'Invalid batch in {f}')
                if first!=seed(c['campaign'],pol,point['id'],stream,i,counts[i]):
                    raise ValueError(f'non-contiguous or duplicate seeds in {f}')
                part=slice(start,start+size)
                rows[i].append(validate_events(e[i],events[part],flags[part]))
                start+=size
                counts[i]+=size
                cpu[i]+=seconds
            if len(events)!=start:raise ValueError('truncated events')
    return [np.ma.concatenate(r) if r else np.empty(0) for r in rows],cpu

def generate(root,c,point,pol,stream,target,resources,deadline):
    target=np.asarray(target)
    if target.shape!=(c['grid'][2],) or target.max()>=2**20 or target.min()<0 or target.dtype.kind not in 'iu':
        raise ValueError('invalid row counts')
    folder=storage(root,pol,point,stream)
    folder.mkdir(parents=True,exist_ok=True)
    rows,cpu=load(folder,c,point,pol,stream)
    counts=np.array(list(map(len,rows)))
    del rows
    seq=len(list(folder.glob('part*.npz')))
    chunk=c['simulation_chunk']
    while np.any(counts<target):
        missing=np.flatnonzero(counts<target)
        for start in range(0,len(missing),chunk):
            if time.monotonic()>=deadline:raise TimeoutError('Budget reached. Resume with another allocation.')
            ids=missing[start:start+chunk]
            sizes=np.minimum(target[ids]-counts[ids],c['max_particles_per_batch'])
            seeds=[seed(c['campaign'],pol,point['id'],stream,i,counts[i]) for i in ids]
            batch=invoke(folder,c,point,pol,list(zip(ids,sizes,seeds)),resources['threads'])
            write(folder/f'part{seq:08d}.npz',indices=ids,sizes=sizes,first=seeds,
                  format=FORMAT,events=np.concatenate([v for v,_,_ in batch]),
                  flags=np.concatenate([b for _,b,_ in batch]),seconds=[t for _,_,t in batch])
            seq+=1
            counts[ids]+=sizes
            print(pol,point['id'],stream,int(counts.sum()),'/',int(target.sum()),flush=True)
