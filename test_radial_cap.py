"""Outward radial cap regression tests for the EL9 CPU solver."""
import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

from design import NAMES
from simulation import ROOT, invoke

POINT = dict(theta=[5.4902387199752622, 1.464642982929945, 0.96297263167798519,
                    7.6583355776965618, 71.123382705263793])
SEED = 2184246301586096469
ENERGY = 61.000015592796395


class RadialCap(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def track(self, mode, energy=ENERGY, seed=SEED, polarity=1, steps=4):
        opts = [f'--{name}={value:.17g}' for name, value in zip(NAMES, POINT['theta'])]
        subprocess.run([ROOT / 'ParticleTest', *opts, f'--polarity={polarity}',
                        f'--ekin={energy}', f'--seed={seed}', f'--max-step={steps}',
                        '--radial-cap='+mode, self.folder/'track.csv'], check=True, timeout=10)
        with (self.folder/f's{seed}_track.csv').open() as f:
            return list(csv.DictReader(f))

    def test_outward_first_and_all(self):
        first, all_steps = self.track('first'), self.track('all')
        self.assertEqual(len(first), 3)
        self.assertEqual(len(all_steps), 3)
        self.assertEqual(first[0], all_steps[0])
        self.assertEqual(first[1]['proposed_dr[AU]'], all_steps[1]['proposed_dr[AU]'])
        self.assertEqual([r['capped'] for r in first], ['1','0',''])
        self.assertEqual([r['capped'] for r in all_steps], ['1','1',''])
        for row in all_steps[:-1]:
            self.assertGreater(float(row['proposed_dr[AU]']), float(row['c_dt[AU]']))
            self.assertEqual(row['dr[AU]'], row['c_dt[AU]'])
            self.assertAlmostEqual(float(row['dr[AU]']), float(row['dt[s]'])*2.99792e8/1.496e11)
        self.assertEqual(first[1]['dr[AU]'], first[1]['proposed_dr[AU]'])
        self.assertAlmostEqual(float(first[1]['r[AU]']), 7.255972552264854)
        self.assertAlmostEqual(float(all_steps[-1]['r[AU]']), 820.2366844713373)
        self.assertAlmostEqual(float(all_steps[-1]['Ek[GeV]']), 61.047184821855268, places=10)

    def test_unaffected_directions(self):
        for seed, direction in [(100, 1), (101, -1)]:
            step = self.track('all', 1.2299245472736369, seed, -1, 1)[0]
            self.assertGreater(direction*float(step['proposed_dr[AU]']), 0.)
            self.assertLess(float(step['proposed_dr[AU]']), float(step['c_dt[AU]']))
            self.assertEqual(step['dr[AU]'], step['proposed_dr[AU]'])
            self.assertEqual(step['capped'], '0')

    def test_runner_and_default(self):
        config = dict(grid=[.43299,100,2000])
        def run():
            return invoke(self.folder, config, POINT, 1, [(1216,1,SEED)], 1)[0][0][0]
        for mode, expected in [(None,.7791053731453909),('off',.7791053731453909),
                               ('first',29.084126707192606),('all',47.16922905887067)]:
            if mode:
                config['radial_cap'] = mode
            self.assertAlmostEqual(run()*1000, expected, places=8)

    def test_invalid_mode(self):
        for exe, opts in [('ParticleTest', []), ('HelProp', ['--etoa=1,2,2'])]:
            p = subprocess.run([ROOT/exe, *opts, '--radial-cap=invalid', self.folder/'x'],
                               capture_output=True, text=True, timeout=5)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('--radial-cap must be', p.stderr)


if __name__ == '__main__':
    unittest.main()
