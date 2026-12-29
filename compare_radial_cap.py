"""Replay the 61 GeV example and three complete rows per polarity, with identical seeds."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SOLVER = ROOT
sys.path.insert(0, str(SOLVER))
from reconstruct import spectra, weights
from simulation import verify

SEED = 2184246301586096469
ENERGY = 61.000015592796395
MODES = ('off', 'first', 'all')
ROWS = (16, 1216, 1999)


def save(file, rows):
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def replay(directory, options, requests, mode=None, threads=2):
    plan = directory / 'plan.csv'
    audit = directory / 'exit.txt'
    events = directory / 'events.txt'
    plan.write_text(''.join(f'{i},{n},{s}\n' for i, n, s in requests))
    args = [x for x in options if not x.startswith('--nthread=')]
    if mode is not None:
        args.append('--radial-cap=' + mode)
    cmd = [SOLVER / 'HelProp', *args, f'--nthread={threads}',
           f'--row-plan={plan}', f'--exit-audit={audit}', events]
    subprocess.run(cmd, check=True, timeout=75, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    records = {}
    for line in audit.read_text().splitlines():
        i, seed, available, shift, radius = line.split()
        assert available == '1' and float(radius) >= 100
        key = (int(i), int(seed))
        assert key not in records
        records[key] = (float(shift), float(radius))
    assert list(records) == [(i, s+j) for i, n, s in requests for j in range(n)]
    return records


def track(directory, options, seed, energy, mode, steps=10):
    args = [x for x in options if not x.startswith(('--linear-bin=', '--nthread=', '--etoa='))]
    path = directory / (mode + '.csv')
    cmd = [SOLVER / 'ParticleTest', *args, '--radial-cap=' + mode, f'--ekin={energy}',
           f'--seed={seed}', f'--max-step={steps}', path]
    subprocess.run(cmd, check=True, timeout=10)
    with path.with_name(f's{seed}_' + path.name).open() as f:
        return list(csv.DictReader(f))


def compare(pilot, directory, out, legacy_pilot=False):
    tasks = json.loads((pilot / 'pilot.json').read_text())['tasks']
    summary, event, tracks = [], [], {}
    for key in ('p28_plus', 'p28_minus'):
        task = tasks[key]
        requests = [r for r in task['requests'] if r[0] in ROWS]
        assert [r[0] for r in requests] == list(ROWS)
        options = task['options']
        with np.load(pilot / 'data' / 'diagnostics' / (key + '.npz')) as z:
            energy = dict(zip(z['indices'], z['etoa_grid']))
            baseline = {(int(i), int(s)+j): (float(delta[j]), float(r[j]))
                        for i, s, delta, r in zip(z['indices'], z['first'], z['signed_delta_gev'], z['exit_au'])
                        if i in ROWS for j in range(len(r))}
        spec = next(spectra(SOLVER, task['polarity']))
        for mode in MODES:
            records = replay(directory, options, requests, mode)
            if mode == 'off':
                assert records.keys() == baseline.keys(), 'Pilot seed addresses differ'
                changed = sum(records[k] != baseline[k] for k in records)
                if changed and not legacy_pilot:
                    raise ValueError(f'{key} has {changed} changed exits. For a pre-fix pilot, use --legacy-pilot.')
                print(f'{key} has {changed} changed exits out of {len(records)} against the pilot.')
                # Isolate the cap effect from the change in inner-boundary geometry.
                baseline = records
            sample = [(1216, 12, requests[1][2]+336)]
            check = replay(directory, options, sample, None if mode == 'off' else mode, threads=1)
            assert all(records[k] == v for k, v in check.items())
            if key == 'p28_plus':
                rows = track(directory, options, SEED, ENERGY, mode)
                assert len(rows) == 3
                tracks[mode] = rows
                delta, radius = records[1216, SEED]
                if mode != 'off':
                    for i, row in enumerate(rows[:-1]):
                        proposed, applied, limit, dt = map(float, (row['proposed_dr[AU]'], row['dr[AU]'],
                                                                  row['c_dt[AU]'], row['dt[s]']))
                        assert np.isclose(limit, dt * 2.99792e8 / 1.496e11, rtol=1e-14, atol=0)
                        expected = min(proposed, limit) if i == 0 or mode == 'all' else proposed
                        assert applied == expected and int(row['capped']) == int(applied < proposed)
                    assert float(rows[-1]['r[AU]']) == radius
                    assert abs(float(rows[-1]['Ek[GeV]']) - ENERGY - delta) < 2e-14
                    save(out / (mode + '_track.csv'), rows)
                event.append(dict(mode=mode, seed=SEED, energy_GeV=ENERGY,
                                  exit_AU=radius, shift_MeV=1000*delta))
            for i, n, s in requests:
                x = [(i, s+j) for j in range(n)]
                d, r = np.array([records[q] for q in x]).T
                original = np.array([baseline[q][0] for q in x])
                w0, w = weights(np.array([energy[i]]*2), np.array([original, d]), spec)
                # Same launched seeds, including negative shifts in both estimators.
                rel = w.mean()/w0.mean()
                se = (w-rel*w0).std(ddof=1) / np.sqrt(n) / w0.mean()
                summary.append(dict(point=key, mode=mode, row=i, energy_GeV=energy[i], count=n,
                                    beyond_1000_AU=int(sum(r>1000)), max_AU=r.max(),
                                    negative=int(sum(d<0)), changed_shift=int(sum(original != d)),
                                    mean_shift_MeV=1000*d.mean(), all_exit_flux_change_pct=100*(rel-1),
                                    paired_se_pct=100*se))
    a, b = tracks['first'], tracks['all']
    assert a[0] == b[0] and a[0]['capped'] == '1'
    assert a[1]['proposed_dr[AU]'] == b[1]['proposed_dr[AU]'] and a[1]['capped'] == '0' and b[1]['capped'] == '1'
    assert np.isclose(float(a[1]['r[AU]']), 7.255972552264854, rtol=1e-12)
    assert np.isclose(float(b[-1]['r[AU]']), 820.2366844713373, rtol=1e-12)
    save(out / 'event.csv', event)
    save(out / 'rows.csv', summary)
    print('Verified paired cap replays against the current uncapped solver and checked both thread counts.')
    print('ParticleTest and HelProp agree for both capped modes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True, help='Pilot directory with pilot.json and data/diagnostics/')
    parser.add_argument('--legacy-pilot', action='store_true',
                        help='Allow pre-fix pilot exits to differ. Use fresh uncapped exits as the reference.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Checks require Python assertions')
    print(verify())
    args.out.mkdir()
    with tempfile.TemporaryDirectory() as scratch:
        compare(args.pilot, Path(scratch), args.out, args.legacy_pilot)
