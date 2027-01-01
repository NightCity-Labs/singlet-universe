"""Reproduce the linked calculation in an empty directory, with no chapter caches.

Usage from the project root: python3 publication/reproduce.py [NEW_OUTPUT_DIRECTORY]
Only an explicitly supplied new directory retains the JSON and Markdown.
"""
import json
from math import hypot, isclose, sqrt
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data):
    """Regression and consistency tests. Tolerances concern printed digits."""
    obs, details, cosmo = (data[key] for key in ('observables', 'details', 'cosmology'))
    variations = data['scan']
    require(len(variations) == 36, 'incomplete set of particle variations')
    require(max([details['fixed_point_error']] + [v['fixed_point_error'] for v in variations.values()]) < 1e-8,
            'convergence failure')
    for key, row in data['comparison'].items():
        require(row['linked'] == obs[key], f'stale value for {key}')
        require(isclose(row['fractional_difference'], obs[key]/row['measured']-1, abs_tol=1e-12), key)
    counted = {k: v for k, v in data['comparison'].items() if v['counted']}
    for keep, n, close in [(counted, 26, 20), (counted.keys()-{'alem', 's2w'}, 24, 18)]:
        require(len(keep) == n and sum(abs(counted[k]['fractional_difference']) < .01
                                       for k in keep) == close, 'count at one percent')
    for key, val, digits in [('Mt',173.28,2), ('mH',125.34,2), ('Vus',.224449,6), ('s12',.318107,6)]:
        require(round(obs[key], digits) == val, key)
    require(round(variations['return_99_percent']['Vus'], 6) == .222407, 'return')
    require(round(variations['eigenvalues']['Mt'], 2) == 173.07, 'projection')
    require(cosmo['scope'].startswith('Six-temperature'), 'use --plasma for the full check')
    for key, val, digits in [('H_Lambda_km_s_Mpc',56.52,2), ('H0_km_s_Mpc',68.05,2),
                             ('omega_b',.02299,5), ('omega_odd',.11997,5), ('omega_nu',.00063,5),
                             ('omega_m',.14359,5), ('r',.01283,5), ('YB',8.93e-11,13)]:
        require(round(cosmo[key], digits) == val, key)
    for suffix in ('', '_equilibrium'):
        omega = sum(cosmo[k] for k in ('omega_b'+suffix, 'omega_odd', 'omega_nu'))
        require(isclose(omega, cosmo['omega_m'+suffix], rel_tol=1e-11), 'density sum')
        rate = hypot(100*sqrt(omega), cosmo['H_Lambda_km_s_Mpc'])
        require(isclose(rate, cosmo['H0'+suffix+'_km_s_Mpc'], rel_tol=1e-11), 'expansion rate')


def main():
    if len(sys.argv) > 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else None
    if out and out.exists():
        raise SystemExit('Choose a new directory. Existing files are left untouched.')
    files = (HERE/'linked-files.txt').read_text().splitlines()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for f in files:
            src = ROOT/f
            require(src.is_file() and src.resolve().is_relative_to(ROOT) and not Path(f).is_absolute()
                    and '..' not in Path(f).parts, f'bad manifest entry {f}')
            dest = base/f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)

        def run(*args, **kw):
            return subprocess.run([sys.executable, *args], cwd=base, env=env, check=True, **kw)

        print(f'Running the calculation from {len(files)} source and data files.', flush=True)
        raw = run('rules/linked.py', '--scan', '--plasma', stdout=subprocess.PIPE).stdout
        verify(json.loads(raw))
        table = run('rules/linked_tables.py', input=raw, stdout=subprocess.PIPE).stdout
        if (ROOT/'rules/COMPARISON.md').exists():
            require(table.splitlines() == (ROOT/'rules/COMPARISON.md').read_bytes().splitlines(),
                    'regenerated comparison differs from rules/COMPARISON.md')
        run('rules/linked_check.py')
    if out:
        out.mkdir(parents=True, exist_ok=False)
        (out/'calculation.json').write_bytes(raw)
        (out/'COMPARISON.md').write_bytes(table)
    print('Linked tests, variation checks, plasma, density sums and rates passed.')


if __name__ == '__main__':
    main()

