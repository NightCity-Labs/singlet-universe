"""Numbers of chapter 20, comparison with experiment.

The program reads the texts of chapters 8 to 18 and checks that every number that is compared here still stands there, recalculates the differences and
the counts, and checks what is derived from them in the text. Run: python3 chapter_check.py (a second).
"""
import math, os, re
from results import R, BY, MASSES

HERE = os.path.dirname(os.path.abspath(__file__)); done = []
text = lambda c: re.sub(r'\s+', ' ', open(os.path.join(HERE, '..', c, 'chapter.tex')).read())
TEX = text('20_comparison')


def check(what, ok, note=''):
    done.append(bool(ok)); print(('ok   ' if ok else 'FAIL ') + what + (f'  [{note}]' if note else ''))


print('The numbers of the chapters')
for r in R:
    t = text(r['chapter']); missing = [s for s in r['strings'] if s not in t]; check(f"{r['key']:6} in {r['chapter']}", not missing, str(missing) if missing else f"{r['pull']:+.2f}")
OTHER = {'10_families': ['2.9963\\pm0.0074', '2.4\\times10^{34}', '4.7\\times10^8'], '11_condensate': ['G\\mu=1.7\\times10^{-16}', '27 MeV lower'], '08_scales': ['\\frac7{16}T$ in this volume', '\\frac{31}{60}T'],
         '16_baryogenesis': ['1.02(6)', '8.71(6)\\times10^{-11}', '+63^\\circ'], '18_dark_energy': ['56.7(3)', '56.9(3)', '\\frac{3m_2^4}{64\\pi^2}', '120.2(7)', '57.1(5)', '3.6\\times10^{-5}', '37 orders of magnitude'],
         '12_couplings': ['v=246.14~{\\rm GeV}', '0.631531'], '13_leptons': ['58.7', '3.8', '206.768', '1756.6', '213.2', '55.0', '48.4', '50.1(1)', '4.5\\sigma', '1776.97', '1\\times10^{-5}'],
         '14_quarks': ['1.4\\times10^{-12}', '3\\times10^{-28}', '1.8\\times10^{-26}', '10^{-27}', '7.3', '13.01', '0.224450', '0.041184', '0.003776', '15.49'], '17_dark_matter': ['0.120(1)', '0.1200(12)', '1.54\\times10^7', '1.00(1)'], '15_inflation': ['0.0128', '0.9726\\pm0.0028', '0.9679\\pm0.0033', '<0.036', '51.9', '2.03\\times10^{-9}', '0.0098', '0.0040']}
for c, ss in OTHER.items(): t = text(c); m = [s for s in ss if s not in t]; check(f'other numbers from {c}', not m, str(m) if m else '')

wb = [x * .0224 for x in (1.02,)]; wm = [x + .120 + .0587 / 93.14 for x in wb]; h = [100 * math.sqrt(x + .567**2) for x in wm]; check('contents of the Universe: 0.143 with 0.143 measured, rate 68.2 km/s/Mpc', all(abs(x - .143) < .0006 for x in wm) and all(round(x, 1) == 68.2 for x in h), f'{wm} {h}')

check('both amounts: 1.02 and 1.00', all(s in TEX for s in ('calculated as 1.02(6) and 1.00(1)',)))

# Keep the alternate calculations distinct from the original 26 rows.
check('complete return and its twelve pulls', all(x in TEX for x in ('0.22445', '0.041184', '0.003776', '15.49')))
check('vacuum rate, ceiling and observation', '56.7(3) km/s/Mpc & 56.9(3)' in TEX and '120.2(7)' in TEX and round(120.2 * math.sqrt(2)/3, 1) == 56.7)
check('Dirac transition and alternative matching scale', all(x in TEX for x in
      (r'two neutrino transitions form one process at $\mu_0$, giving $m_3=50.1(1)$', r'at $M_3$ gives $m_3=48.4$', r'unit at rest gives $m_3=63.4$')))
# Recompute the numbers used in the comparison from both quark matrices.
import sys, importlib.util
qdir = os.path.join(HERE, '..', '14_quarks')
sys.path.insert(0, qdir)
import running as quarks
spec = importlib.util.spec_from_file_location('quark_checks', os.path.join(qdir, 'chapter_check.py'))
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
full = quarks.returned()
leading = quarks.returned(complete=False)
right = quarks.returned(right=True)
check('same finite matching for the two returns', round(quarks.SITE_FINITE, 6) == .995395 and
      [round(tests.chi2(o), 2) for o in (leading, full, right)] == [13.01, 15.49, 15.38])
check('shift of alpha from the right threshold', round(right['alpha'] - full['alpha'], 5) == .00481)
for key, result in BY.items():
    if result['chapter'] != '14_quarks':
        continue
    if key.startswith('y'):
        value = full['y_' + key[1]] * 10**('bcsdu'.index(key[1]) + 2)
    else:
        value = full['sin2b' if key == 's2b' else key]
    check('matrix prediction for ' + key, math.isclose(value, result['calc'], rel_tol=1.e-9))
print('The differences')
one = [r for r in R if r['independent']]; check('26 independent numbers', len(one) == 26)
a = [abs(r['pull']) for r in one]; n = (sum(x < 1 for x in a), sum(1 <= x < 2 for x in a), sum(x >= 2 for x in a)); check('20 below one unit, 4 between one and two, 2 above two', n == (20, 4, 2), str(n) + ' ' + str([r['key'] for r in one if abs(r['pull']) >= 1]))
print('     expected for errors with a normal distribution:', [round(26 * p, 1) for p in (.6827, .2718, .0455)])
rows = {}                                                                       # rows of the large table: | calculated | theory | measured | difference |
for line in open(os.path.join(HERE, 'chapter.tex')).read().split('\n'):
    m = re.match(r'%(\w+)$', line.strip())
    if m: key = m[1]; continue
    if line.count('&') >= 4 and 'key' in dir() and key: rows[key] = line; key = None
for k, line in rows.items():
    r = BY[k]; p = re.search(r'\$([+-]?\d+(?:\.\d)?)\$ *(?:&[^&]*)?\\\\', line); v = float(p[1]) if p else None
    check(f'difference of {k} in the table', p and abs(v - r['pull']) < (.0501 if '.' in p[1] else .501), f"{r['pull']:+.2f} {v}")
check('every result is in the table', set(rows) == set(BY), str(set(BY) - set(rows)))
s = BY['s12']; check('solar angle: 2.3 sigma from JUNO, 2.6 from the global fit', round((s['calc'] - .3036) / .0064, 1) == 2.3 and round(s['pull'], 1) == 2.6)
def partner_angle(sine_squared):
    return 1 - 2 / (3 * (1 - sine_squared))
solar = partner_angle(BY['s13']['meas'])
reactor = partner_angle(BY['s12']['meas'])
check('fixed electron projection tested in both directions',
      round(solar, 4) == .3181 and round(reactor, 4) == .0423
      and '0.0423' in TEX and 1.8 < reactor / BY['s13']['meas'] < 2,
      f'{solar:.7f} {reactor:.7f}')
mp = 1.22089e19
a = 9/16
varrho = math.sqrt(math.pi/a)
level_four = mp * varrho**(-15)
mw = level_four**3/(varrho * mp**2)
a_meas = math.pi * (BY['MW']['meas'] / mp)**(1/23)
da = a_meas * BY['MW']['up']/(23*BY['MW']['meas'])
check('four scale iterations and inverse determination of patch energy',
      abs(mw/(mp*(a/math.pi)**23)-1) < 1e-13 and round(mw,3)==BY['MW']['calc']
      and round(a_meas,6)==.562500 and round(da*1e6)==2 and '0.562500(2)' in TEX,
      f'{mw:.6f} GeV, {a_meas:.8f} +/- {da:.8f}')
check('weak mixing angle in units of combined error',
      round(BY['s2w']['pull'],1)==-1.4 and '1.4$ combined errors' in TEX)
check('m_mu/m_e: equal to the measured value within the theoretical error, each lepton mass within 1e-5', abs(BY['mue']['pull']) < .1 and all(abs(c / m_ - 1) < 1.05e-5 for n_, c, m_, _ in MASSES if n_ in ('e', r'\mu', r'\tau')), str([f'{c / m_ - 1:+.1e}' for n_, c, m_, _ in MASSES if n_ in ('e', r'\mu', r'\tau')]))
check('n_s: 1.1 sigma below Planck + ACT + SPT, 3.0 with DESI', round((.9679 - .9642) / .0033, 1) == 1.1 and round((.9726 - .9642) / .0028, 1) == 3.0)

print('The choices')
# The same numeral can occur for different observables in the same chapter.
# Compare the chosen and rejected assignments within their own labelled tables.
def assignments(source, label):
    body = source.split(r'\label{'+label+'}', 1)[1].split(r'\end{tabular}', 1)[0]
    body = body.split(r'\colrule', 1)[1].replace(r'\noalign{\vskip2pt}', '')
    return [tuple(x.strip() for x in row.split('&')) for row in body.split(r'\\') if row.strip()]


def matches(rows, selector, chosen, alternative):
    relevant = [row for row in rows if selector in row[0]]
    if len(relevant) != 1 or len(relevant[0]) != 3:
        return False
    left, middle, right = relevant[0]
    return (all(s in left + ' ' + middle for s in chosen)
            and all(s.lower() in right.lower() for s in alternative))


a13 = assignments(text('13_leptons'), 'tab:which')
a20 = assignments(TEX, 'tab:choices')
check('five assignment rows in each table', len(a13) == len(a20) == 5)
cases = [
    ('W mass', '$M_W', '$M_W', ['Breit-Wigner', 'energy-dependent width'], ['Breit-Wigner', 'energy-dependent width'],
     [r'$\sqrt{\mathrm{Re}\,s_{\rm p}}$', '27 MeV lower', '3.5 times the experimental error']),
    ('Koide', "Koide's", "Koide's", ['pole masses', r'\delta_\tau'], ['pole masses', 'tau correction'],
     ['common running scale', r'$m_\tau=1756.6$ MeV', 'measured', '$m_e$', r'$m_\mu$']),
    ('electron fraction', "electron's fraction", "electron's fraction", ['mass in the site'], ['mass in the site'],
     ['both conditions on the pole masses', r'$m_\mu/m_e=213.2$']),
    ('quarks', 'Matrices of the quarks', 'quark couplings', ['common matrix', r'above $\MR$'], ['common matrix', r'above $\MR$'],
     [r'separate $Y_d$ above $\MR$', '$m_b/m_s=55.0$', 'leading logarithm']),
    ('neutrino mass', 'Dirac matrix of the neutrinos', 'neutrino transitions',
     [r'$\mu_0$', '$m_3=50.1(1)$ meV'], [r'$\mu_0$', '$m_3=50.1(1)$ meV'],
     ['equality with the charged-lepton couplings at $M_3$ gives $m_3=48.4$ meV',
      'unit at rest gives $m_3=63.4$ meV']),
]
for name, key13, key20, chosen13, chosen20, alternative in cases:
    check(name + ' assignments in chapters 13 and 20',
          matches(a13, key13, chosen13, alternative) and matches(a20, key20, chosen20, alternative))
check('transition patterns are separate from choices of scale',
      '0.311' in text('13_leptons').split(r'\label{tab:patterns}')[1].split(r'\end{tabular}')[0]
      and all('0.311' not in cell for row in a13+a20 for cell in row))
check('loop sensitivity of the heavy mass ratio',
      r'\frac14\delta=0.10\%' in text('11_condensate') and r'$-0.10\%$ from the running couplings' in TEX
      and r'A change of 1\% in this ratio changes the amount by 12\%' in text('16_baryogenesis')
      and r'$1\%$ changes the yield by about $12\%$' in TEX)
check('the form factor of the dark matter is one', r'F(\mu^2)=1' in text('17_dark_matter'))
check('Planck mass in the denominator of the expansion rate',
      all((r'm_2^2/(\sqrt{8\pi}\,\MP)' in s or r'\frac{m_2^2}{\sqrt{8\pi}\,\MP}' in s) and r'm_2^2/\sqrt{8\pi}\,\MP' not in s
          for s in (text('18_dark_energy'), TEX)))



MW = lambda a: 80.361 * (a / (9 / 16))**.75; check('M_W for the energies 31/60 and 7/16 of a block of level 4: 75.4 and 66.6 GeV', round(MW(31 / 60), 1) == 75.4 and round(MW(7 / 16), 1) == 66.6 and '75.4' in TEX and '66.6' in TEX, f'{MW(31 / 60):.2f} {MW(7 / 16):.2f}')
f = math.sqrt((9 / 16) / (383 / 720)); check('rate of inflation with the fermions 2.8% higher', round(100 * f - 100, 1) == 2.8 and '2.8\\%' in TEX)
# the integration of chapter 15 with the higher rate gives 51.91 e-folds in place of 51.90 and 2.245e-9; here the square of the rate and the change with N^2
check('A_s: 2.12e-9 at mu becomes 2.25e-9, 4.8 sigma', round(2.122 * f**2 * (1 + 2 * .01 / 51.9), 2) in (2.24, 2.25) and round((2.245 - 2.10) / .03, 1) == 4.8)

print('The tests')
check('reheating interval in the section on the tests',
      r'r=0.0134\text{ to }0.0111' in text('15_inflation') and r'0.0111\le r\le0.0134' in TEX)
check('flat-universe rate with rounded simultaneous inputs',
      round(.02299 + .11997 + .00063, 5) == .14359 and round(math.hypot(100 * math.sqrt(.14359), 56.52), 2) == 68.05
      and '0.14359' in TEX and '68.05' in TEX)
check('solar fit uses the upper error for the higher calculated value',
      (s['up'], s['down']) == (.0054, .0055) and s['error'] == s['up'])
forecast = .005 * .3036
check('JUNO illustration at 0.5 percent precision',
      round(forecast, 4) == .0015 and round(abs(s['calc'] - .3036)/forecast, 1) == 9.6
      and '9.6 projected errors' in TEX and '0.0015' in TEX)
check('r: 0.0128 is 11 sigma for an error of 0.0012 and 6 for 0.002; the Starobinsky model 0.0088 away, 7 and 4', round(.0128 / .0012) == 11 and round(.0128 / .002) == 6 and round(.0088 / .0012) == 7 and round(.0088 / .002) == 4)
for key in ('alpha', 'gamma'):
    delta = abs(BY[key]['calc'] - BY[key]['meas'])
    check(key + ': direct angular difference', f'{delta:.2f}' + r'^\circ' in TEX)

check('sum of the neutrino masses 58.7 meV between the limits 53 and 64.2 meV', 53 < 58.7 < 64.2 and round(8.60 + 50.1, 1) == 58.7)
check('nEDM: limit 60 times the estimate', round(1.8e-26 / 3e-28) == 60)
check('masses span 13 powers of ten', 13 <= math.log10(172.6 / 8.6e-12) < 14, f'{math.log10(172.6 / 8.6e-12):.1f}')
print('     masses, calculated over measured:', ' '.join(f'{m[0]} {m[1] / m[2]:.5f}' for m in MASSES))
print(f'\n{sum(done)} of {len(done)}')
raise SystemExit(0 if all(done) else 1)
