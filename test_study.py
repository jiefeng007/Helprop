import unittest, tempfile, time, json, contextlib, io
from pathlib import Path
from unittest.mock import patch
import numpy as np
from design import seed,design,schedules
from reconstruct import hist,reconstruct,parents,virtual,METHODS
from simulation import ROOT,generate,load,storage
from study import analyze,generate_virtual,export

class Study(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'configs/study.json').read_text())
        self.res=json.loads((ROOT/'configs/resources.json').read_text())
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'study'
        self.root.mkdir()
        # Keep the numerical tests independent of local research spectra.
        fixture = Path(self.tmp.name) / 'inputs'
        (fixture / 'solar_inputs').mkdir(parents=True)
        energy = np.geomspace(0.01, 1e3, 64)
        flux = (1 + energy)**-2.7
        np.savetxt(fixture / 'solar_inputs/LIS.csv', np.column_stack((energy, flux, 0.01*flux)),
                   delimiter=',', header='energy,proton,antiproton')
        for module in ('study', 'run'):
            source = patch(module + '.SOURCE', fixture)
            source.start()
            self.addCleanup(source.stop)

    def test_design(self):
        pts=design(self.c)
        self.assertEqual(len(pts),96)
        e=np.linspace(*self.c['grid'])
        a=schedules(self.c,e)
        self.assertEqual(a['anchor'].sum(),801600)
        for v in a.values():self.assertTrue(v[0] and v[-1])
        first=[seed(0,s,i,r,j) for i in range(3) for s in (1,-1)
               for j in (0,1,1999) for r in ('pilot','reference','repeat','measurement')]
        self.assertGreaterEqual(min(np.diff(sorted(first))),2**20)

    def test_staged_calibration(self):
        from run import execute
        from types import SimpleNamespace
        import sys
        import types
        c=self.c
        c.update(grid=[.5,10,33],train=6,validation=1,test=1,calibration=1,
                 particles=[400],strides=[1,16],reference_particles=400,
                 max_particles_per_batch=20000)
        pts=design(c)
        args=SimpleNamespace(out=self.root,polarity=0,points=1,method='linear',policy='mixed',reference_n=None,screen=False)
        def fake(folder,c,point,pol,requests,threads):
            return [(np.random.default_rng(s).uniform(-.08,.1,n),np.ones(n,dtype=np.uint8),.001*n) for i,n,s in requests]
        lock=types.SimpleNamespace(flock=lambda *a:None,LOCK_EX=1,LOCK_NB=2)
        with patch.dict(sys.modules,{'fcntl':lock}),patch('run.verify',return_value={'exe':'mock'}),patch('simulation.invoke',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            for stage in ['pilot','calibrate','analyze']:
                args.stage=stage
                execute(args,c,self.res,pts,np.linspace(*c['grid']))
            self.assertTrue((self.root/'pilot_cost.csv').is_file())
            for pol in ['+1','-1']:
                report=(self.root/'analysis'/pol/'mixed/linear/accuracy.csv').read_text()
                self.assertIn('wasserstein',report)
                self.assertIn('alternating',report)
            c['campaign']+=1
            with self.assertRaises(ValueError):execute(args,c,self.res,pts,np.linspace(*c['grid']))

    def test_rows(self):
        events=[np.ma.array([0,.01,-1],mask=[0,0,1]),np.empty(0),np.array([.2,.25])]
        a,n,first=hist(events,np.array([3,0,2]),.1)
        for method in METHODS:
            m=reconstruct(np.arange(3),a,method)
            np.testing.assert_allclose(m.sum(1),1)
            np.testing.assert_allclose(m[[0,2]],np.eye(3)[[0,2]])
            self.assertTrue((m>=0).all())
        self.assertEqual(reconstruct(np.arange(3),a,'wasserstein')[1,1],1)

    def test_virtual(self):
        u=np.random.default_rng(14).random((32,5))
        for kind in ('simplex','quadratic','wasserstein'):
            self.assertIsNone(parents(u,np.full(5,-1.),kind))
            ids,w=parents(u,u.mean(0),kind)
            m=virtual(np.tile(np.eye(3),(len(w),1,1)),w,kind)
            np.testing.assert_allclose(m,np.eye(3),atol=1e-10)

    def test_resume_and_outputs(self):
        c=self.c
        c.update(grid=[.5,5,33],particles=[4],strides=[2],train=7,validation=1,test=1,
                 adaptive_points=0,reference_particles=8,max_particles_per_batch=3,virtual_ratio=.2)
        e=np.linspace(*c['grid'])
        pts=design(c)
        pts[-1]['u']=np.mean([p['u'] for p in pts[:7]],axis=0).tolist()
        def fake(folder,c,point,pol,requests,threads):
            return [(np.random.default_rng(s).uniform(-.15,.25,n),np.ones(n,dtype=np.uint8),.001*n) for i,n,s in requests]
        policy='n4_s2'
        alloc=schedules(c,e)[policy]
        with patch('simulation.invoke',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            for p in pts:
                def add(stream,n):
                    generate(self.root,c,p,1,stream,n,self.res,time.monotonic()+60)
                add('measurement',alloc)
                path=storage(self.root,1,p,'measurement')
                before=load(path,c,p,1,'measurement')[0]
                add('measurement',alloc+1)
                after=load(path,c,p,1,'measurement')[0]
                for i,row in enumerate(before):np.testing.assert_array_equal(row,after[i][:len(row)])
                if p['role']!='train':add('reference',np.full(len(e),8))
            analyze(self.root,c,pts,e,'linear',self.res,policy)
            generate_virtual(self.root,c,pts,e,'linear',self.res,policy)
            export(self.root,self.res)
        folder=self.root/'analysis/+1'/policy/'linear'
        with np.load(folder/'virtual/simplex_00000.npz') as f:
            self.assertTrue((f['parents']<7).all())
            self.assertLess(f['first_bin'],0)
            self.assertTrue(np.any(f['elis_grid']<0))
            np.testing.assert_allclose(f['matrices'].sum(axis=1),1.)
        self.assertTrue((folder/'accuracy.csv').exists())
        self.assertTrue(list((self.root.parent/'study_export').glob('*.zip')))

if __name__=='__main__':unittest.main()
