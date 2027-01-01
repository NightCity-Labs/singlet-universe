"""Run the checks of the manuscript: python3 run_checks.py, or python3 run_checks.py 13 14 for some chapters.

A check recalculates the numbers and identities of its chapter and compares them with the text in chapter.tex.
All of them together take some minutes. The output of a check that fails is printed."""
import concurrent.futures as cf, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MORE = ('checks', 'scales', 'pairs', 'families', 'gauge', 'fields', 'first_efold', 'light_field')          # besides the programs that end in _check
want = [a.zfill(2) for a in sys.argv[1:]]
jobs = [p for d in sorted((ROOT / 'chapters').glob('[0-9][0-9]_*')) if not want or d.name[:2] in want
        for p in sorted(x for x in d.glob('*.py') if x.stem.endswith('_check') or x.stem in MORE)]
if not want:
    jobs += [ROOT / 'chapters/response_check.py'] + [ROOT / f'shared/checks/{s}.py' for s in ('pair_calculus', 'what_is_told', 'loops_and_masses')]
ENV = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}


def run(path):
    t = time.time()
    r = subprocess.run([sys.executable, path.name], cwd=path.parent, env=ENV, capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    bad = [x for x in lines if re.match(r'\s*(FAIL|WRONG|NO\s\s)', x)]
    return path, bool(r.returncode or bad), time.time() - t, bad or lines[-8:]


failed = 0
with cf.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
    for path, bad, t, lines in pool.map(run, jobs):
        failed += bad
        print(f"{'FAIL' if bad else 'ok  '} {path.relative_to(ROOT)} ({t:.0f} s)", *(lines if bad else []), sep='\n     ', flush=True)
print(f'{failed} of {len(jobs)} checks failed' if failed else f'all {len(jobs)} checks hold')
sys.exit(bool(failed))
