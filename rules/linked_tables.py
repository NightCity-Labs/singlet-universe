"""Render the numerical tables from linked.py --scan JSON on standard input."""
import json
from pathlib import Path
import runpy
import sys


def render(result):
    chapter = Path(__file__).resolve().parents[1] / 'chapters/20_comparison/results.py'
    refs = runpy.run_path(str(chapter))['BY']
    rows = result['comparison']
    assert rows.keys() == refs.keys()
    primary = [r for r in rows.values() if r['counted']]
    within = sum(abs(r['fractional_difference']) < .01 for r in primary)
    print(f"""# Results of the linked calculation

Written by `python3 publication/reproduce.py`.

Of the {len(primary)} quantities counted in Chapter 20, **{within} differ by less than 1%** from their reference central values. This descriptive count uses the values before rounding. It gives equal weight to all rows regardless of experimental precision.

The separate results and references have the precision stored in [Chapter 20](../chapters/20_comparison/results.py). Extra digits in the joint column distinguish runs. The last column is 100 times (joint / reference − 1). The reference for the last three rows comes from an inverse calculation with measured gauge couplings.""")
    units = {'MW': 'GeV', 'Mt': 'GeV', 'mH': 'GeV', 'mix': 'GeV', 'm0': 'MeV',
             'dm31': '10⁻³ eV²', 'delta': 'degrees', 'alpha': 'degrees', 'gamma': 'degrees',
             'yb': '10⁻²', 'yc': '10⁻³', 'ys': '10⁻⁴', 'yd': '10⁻⁵', 'yu': '10⁻⁶',
             'As': '10⁻⁹', 'M3': '10¹⁶ GeV', 'MWR': '10¹⁰ GeV'}
    for flag, title in [(True, 'Counted quantities'), (False, 'Additional comparisons')]:
        print(f'\n## {title}\n')
        print('| Quantity | Unit | Separate | Joint | Reference | Difference (%) |')
        print('|---|---|---:|---:|---:|---:|')
        for k, r in rows.items():
            if r['counted'] != flag:
                continue
            label = refs[k]['label'].replace('|', r'\vert ')
            print(f"| {label} | {units.get(k, '1')} | {r['chapter']:.9g} | {r['linked']:.9g} "
                  f"| {r['measured']:.9g} | {100*r['fractional_difference']:+.4g} |")
    print("""
## Sensitivity to prescription and inputs

Each row solves the particle equations again. The first four variants fix the common coefficient independently of the condensate. Their residual is the running quartic minus the condensate value. Values below 10⁻¹¹ in magnitude are displayed as zero. See [the definitions](linked.py) for all increments.

| Change | Common coefficient | Residual | Top (GeV) | Higgs (GeV) | Vus magnitude | Muon / electron |
|---|---:|---:|---:|---:|---:|---:|""")
    central = {**result['observables'], **result['details']}
    for name, r in [('central', central), *result['scan'].items()]:
        f = r['quartic_residual']
        print(f"| {name} | {r['cq']:.6f} | {f if abs(f)>1e-11 else 0:.4g} | "
              f"{r['Mt']:.5f} | {r['mH']:.5f} | {r['Vus']:.8f} | {r['mue']:.6f} |")


if __name__ == '__main__':
    render(json.load(sys.stdin))
