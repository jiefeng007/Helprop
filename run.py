"""CPU study entry point. Defaults to a read-only preview."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from design import design,schedules,adaptive,refinement_order
from simulation import ROOT,SOURCE,verify,generate,storage,load,sha
from reconstruct import hist,normalize,fold,spectra,reconstruct

def choose(root,c,e,point,pol):
    rows,_=load(storage(root,pol,point,'pilot'),c,point,pol,'pilot')
    ids=np.flatnonzero(list(map(len,rows)))
    if len(ids)<3 or ids[-1]!=len(e)-1:raise ValueError('Complete independent pilot first')
    target=np.full(len(ids),400)
    counts,n,first=hist([rows[i] for i in ids],target,c['delta_step'])
    f,se=fold(e[ids],c['delta_step'],normalize(counts),list(spectra(SOURCE,pol)),n,first=first)
    logf=np.log(f)
    diff=np.diff(logf)/np.diff(np.log(e[ids]))
    bend=100*abs(np.diff(diff))*np.diff(np.log(e[ids]))[1:]/8
    error=np.interp(e,e[ids[1:-1]],bend.max(0))
    noise=np.interp(e,e[ids],se.max(0))
    plan=adaptive(c,e,error,noise)
    # Refine moderately curved gaps at an intermediate cadence.
    for limit,stride in [(.05,8),(.01,16)]:
        idx=(error>limit)&(np.arange(len(e))%stride==0)
        plan[idx]=adaptive(c,e,np.ones(len(e)),noise)[idx]
    return plan,logf.ravel()

def freeze(root,c,pts):
    manifest=dict(study=c,points=pts,solver=verify(),
                  inputs={p.name:sha(p) for p in sorted((SOURCE/'solar_inputs').iterdir()) if p.is_file()},
                  implementation={p.name:sha(p) for p in sorted(ROOT.glob('*.py'))})
    file=root/'manifest.json'
    if file.exists():
        if manifest!=json.loads(file.read_text()):raise ValueError("Run configuration changed. Choose a new run and campaign.")
    else:
        if (root/'events').exists():raise ValueError('unlabelled runs cannot resume')
        tmp=root/'manifest.tmp'
        tmp.write_text(json.dumps(manifest,indent=2))
        tmp.replace(file)

def execute(args,c,res,pts,e):
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(root,c,pts)
        if args.stage=='pilot-report':
            from study import pilot_report
            return pilot_report(root,c,pts,e)
        plans=schedules(c,e)
        if args.stage in ('analyze','virtual','export'):
            from study import analyze,generate_virtual,export
            if args.stage=='export':return export(root,res)
            if args.stage=='virtual':return generate_virtual(root,c,pts,e,args.method,res,args.policy)
            return analyze(root,c,pts,e,args.method,res,args.policy)
        deadline=time.monotonic()+3600*res['cpu_hours']/(res['workers']*res['threads'])
        tasks=[]
        dense=np.full(len(e),max(c['reference_particles'],args.reference_n or 0))
        def add(p,pol,stream,target):
            tasks.append((root,c,p,pol,stream,target,res,deadline))
        polarities=[1,-1] if args.polarity==0 else [args.polarity]
        train=[p for p in pts if p['role']=='train']
        calibration=[train[i] for i in np.linspace(0,len(train)-1,c['calibration'],dtype=int)]
        if args.stage=='pilot':
            for p in train[:args.points]:
                for pol in polarities:add(p,pol,'pilot',plans['n400_s16'])
        elif args.stage=='calibrate':
            candidates=plans.values() if not args.screen else [plans[k] for k in ('dense400','alternating','anchor','mixed','energy','sparse800','sparse1600','sparse3200','sparse6400')]
            envelope=np.maximum.reduce(list(candidates))
            for p in calibration[:args.points]:
                for pol in polarities:
                    add(p,pol,'measurement',envelope)
                    add(p,pol,'repeat',envelope)
                    add(p,pol,'reference',np.full(len(e),c['screen_reference']) if args.screen else dense)
        elif args.stage=='reference':
            for p in [p for p in pts if p['role'] in ('validation','test') and args.split in ('both',p['role'])][:args.points]:
                for pol in polarities:add(p,pol,'reference',dense)
        else:
            selected=train if args.stage=='train-data' else [p for p in pts if p['role'] in ('validation','test')]
            if args.stage=='evaluate-data':
                selected=[p for p in selected if args.split in ('both',p['role'])]
            if args.stage=='refine':
                features=np.array([np.concatenate([choose(root,c,e,p,pol)[1] for pol in (1,-1)]) for p in train])
                selected=[pts[i] for i in refinement_order(pts,features)[:args.limit]]
            for p in selected[:args.points]:
                for pol in polarities:
                    if args.policy=='adaptive':
                        add(p,pol,'measurement',None)
                    else:add(p,pol,'measurement',plans[args.policy])
        def work(task):
            root,c,p,pol,stream,target,res,deadline=task
            if target is None:
                generate(root,c,p,pol,'pilot',plans['n400_s16'],res,deadline)
                target=choose(root,c,e,p,pol)[0]
            generate(root,c,p,pol,stream,target,res,deadline)
        # No two concurrent jobs can write the same point and stream.
        with ThreadPoolExecutor(res['workers']) as pool:
            for i in range(0,len(tasks),res['workers']):
                list(pool.map(work,tasks[i:i+res['workers']]))
        if args.stage=='pilot':
            from study import pilot_report
            pilot_report(root,c,pts,e)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='preview',choices=['preview','pilot','calibrate','train-data','refine','evaluate-data','reference','analyze','virtual','export','pilot-report'])
    parser.add_argument('--out',type=Path,default=ROOT/'runs'/'study')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/study.json')
    parser.add_argument('--resources',type=Path,default=ROOT/'configs/resources.json')
    parser.add_argument('--policy',default='mixed')
    parser.add_argument('--method',choices=['linear','pchip','wasserstein'],default='linear')
    parser.add_argument('--polarity',choices=[0,1,-1],type=int,default=0,help='Generation only, 0 means both')
    parser.add_argument('--limit',type=int,default=4,help='Number of ranked refinement points')
    parser.add_argument('--points',type=int,help='Generate only the first K points in this stage')
    parser.add_argument('--screen',action='store_true',help='Reduced-cost paired calibration before the full cross product')
    parser.add_argument('--split',choices=['validation','test','both'],default='validation')
    parser.add_argument('--reference-n',type=int,help='Top up dense reference stream for calibrate or reference')
    args=parser.parse_args()
    c=json.loads(args.config.read_text())
    if c.get('radial_cap','off') not in ('off','first','all'):
        parser.error('radial_cap must be off, first or all')
    res=json.loads(args.resources.read_text())
    e=np.linspace(*c['grid'])
    pts=design(c)
    if args.points is not None and args.points<1:parser.error("points must be positive")
    if args.screen and (args.stage!='calibrate' or args.reference_n is not None):
        parser.error('--screen only applies to calibrate without --reference-n')
    if args.reference_n is not None and (args.stage not in ('calibrate','reference') or not 1<args.reference_n<2**20):
        parser.error('Use --reference-n only for calibrate/reference with a valid positive count')
    if args.policy not in {*schedules(c,e),'adaptive'}:parser.error("unknown allocation")
    if min(res.values())<=0 or not 0<=c['campaign']<255 or not 33<=len(e)<=4096 or not 1<=c['calibration']<=c['train'] or min(c['simulation_chunk'],c['max_particles_per_batch'],args.limit)<1:
        parser.error('Invalid allocation')
    if c['particles']!=sorted(set(c['particles'])) or min(c['particles'])<=0 or min(c['strides'])<1 or c['reference_particles']<2:
        parser.error('Invalid counts or strides')
    if 'n400_s16' not in schedules(c,e):parser.error('Include pilot values 400 and 16')
    if len(pts)>2**17:parser.error('Design exceeds seed space')
    if args.stage=='preview':
        print('Outward radial cap',c.get('radial_cap','off'))
        print('No simulation. Points per polarity including candidates:',len(pts))
        for k,v in schedules(c,e).items():
            if not k.startswith('n'):print(k,np.count_nonzero(v),'rows',v.sum(),'particles per matrix')
        print('Pilot particles, both polarities:',int(2*c['train']*schedules(c,e)['n400_s16'].sum()))
        plans=schedules(c,e)
        env=np.maximum.reduce([plans[k] for k in ('dense400','alternating','anchor','mixed','energy','sparse800','sparse1600','sparse3200','sparse6400')])
        print('Screen particles per point per polarity:',2*env.sum()+len(e)*c['screen_reference'])
        return
    execute(args,c,res,pts,e)

if __name__=='__main__':
    main()
