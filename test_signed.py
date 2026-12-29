"""Signed energy shift contract from the solver to reconstructed spectra."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from design import NAMES
from reconstruct import hist, centers, normalize, fold, weights, physical_support, reconstruct
from simulation import (EXE, FORMAT, VALID, COMPRESSION_LOSS,
                        invoke, generate, load, storage, validate_events)
from study import event_reference, shapes, union_grid

POINT = dict(id=61, theta=[.12653442404776516, .55317726545035839, 1.2846560915932059,
                          7.4390851771458983, 1.1748961871489882])
SEED = 2186498667060396118
EXPECTED = -.11125799707132114
SPEC = ('p', np.array([.01, 1., 100.]), np.array([100., 10., .001]))


class SignedDelta(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)

    def test_shock_case_cli_and_matrix(self):
        row = invoke(self.root, dict(grid=[.43299,100,2000]), POINT, -1, [(0,1,SEED)], 1)[0]
        self.assertAlmostEqual(row[0][0], EXPECTED, places=11)
        self.assertEqual(row[1][0], VALID | COMPRESSION_LOSS)
        path = self.root / 'matrix.txt'
        cmd = [EXE, '--linear-bin=0', '--etoa=.43299,.4827984092046023,2', '--number=1',
               '--polarity=-1', f'--seed={SEED}', '--nthread=1',
               *[f'--{k}={v:.17g}' for k,v in zip(NAMES, POINT['theta'])], path]
        subprocess.run(cmd, capture_output=True, check=True, timeout=20)
        axis = np.fromstring(path.read_text().splitlines()[0].removeprefix('# DELTA '), sep=' ')
        m = np.loadtxt(path)[:,1:]
        self.assertAlmostEqual(axis[m[0].argmax()], -2.5*.0498084092046023)
        np.testing.assert_allclose(m.sum(axis=1),1.)

    def test_minus_one_is_data_and_failures_are_masked(self):
        x = np.array([-1., -1., -.1, 0., .5, 5.])
        b = np.array([1, 0, 5, 1, 3, 0], np.uint8)
        data = validate_events(2., x, b)
        a,n,first = hist([data], np.array([len(x)]), .5)
        self.assertEqual(first, -2)
        np.testing.assert_array_equal(a, [[1,1,1,1]])
        np.testing.assert_array_equal(n, [4])
        np.testing.assert_allclose(centers(first,4,.5),[-.75,-.25,.25,.75])
        flux,_ = event_reference([data],np.array([2.]),[SPEC])
        self.assertAlmostEqual(flux[0,0], weights(np.array([2.]), x[[0,2,3,4]], SPEC).mean())
        with self.assertRaises(ValueError):
            validate_events(1.,x,b)
        with self.assertRaises(ValueError):
            hist([np.ma.masked_all(3)],np.array([3]),.5)

    def test_storage_resume_and_legacy_rejection(self):
        c = dict(grid=[2.,4.,3], campaign=255, simulation_chunk=3, max_particles_per_batch=3)
        res = dict(threads=1)
        def fake(folder,c,p,pol,requests,threads):
            return [(np.array([-1.,-1.,-.3])[:n],np.array([5,0,1],np.uint8)[:n],.01)
                    for _,n,_ in requests]
        folder=storage(self.root,1,POINT,'pilot')
        with patch('simulation.invoke',side_effect=fake):
            for n in (3,6):
                generate(self.root,c,POINT,1,'pilot',np.array([n,0,0]),res,float('inf'))
        rows,_=load(folder,c,POINT,1,'pilot')
        self.assertEqual(len(rows[0]),6)
        np.testing.assert_array_equal(rows[0].compressed(),[-1.,-.3,-1.,-.3])
        with np.load(folder/'part00000000.npz') as z:
            self.assertEqual(z['format'].item(),FORMAT)
            np.testing.assert_array_equal(z['flags'],[5,0,1])
        np.savez(folder/'part00000002.npz',events=[-1.])
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            load(folder,c,POINT,1,'pilot')

    def test_signed_reference_and_parent_offsets(self):
        m=np.array([[.3,.7]])
        ref=np.array([[0.,.3,.7,0.]])
        np.testing.assert_allclose(shapes(m,ref,.5,-1,-2),[0.,0.,0.],atol=1e-14)
        self.assertEqual(union_grid([dict(first_bin=-2,columns=4),
                                     dict(first_bin=-1,columns=8)]),(-2,9))
        e=np.array([.2, .7, 1.2])
        counts=np.array([[0,0,1,1],[0,0,0,0],[1,1,0,1]])
        for method in ('linear','pchip','wasserstein'):
            pm=physical_support(e,reconstruct(e,counts,method),-3,.5)
            np.testing.assert_allclose(pm.sum(1),1.)
            np.testing.assert_allclose(pm[[0,2]],normalize(counts[[0,2]]))
            self.assertEqual(pm[1,0],0)
            flux,_=fold(e,.5,pm,[SPEC],first=-3)
            self.assertTrue(np.isfinite(flux).all())
            self.assertGreater(flux.min(),0.)
        # The first bin straddles zero exit energy. Use its positive midpoint.
        f,_=fold(e[:1],.5,np.array([[1.]]),[SPEC],first=-1)
        self.assertAlmostEqual(f.item(),weights(e[:1],np.array([-.1]),SPEC).item())
        with self.assertRaises(ValueError):
            fold(e[:1],.5,np.array([[1.]]),[SPEC],first=-2)


if __name__ == "__main__":
    unittest.main()
