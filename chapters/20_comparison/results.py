"""The results of chapters 5 to 15 that can be compared with a measurement. Used by chapter_check.py and figures.py.

Each entry: key, label for the figure, group, calculated value, theoretical error (None if the chapter gives none), measured value, error upward,
error downward, 1 if it is one of the independent numbers, chapter, strings that must stand in the text of that chapter."""
import math

R = [
    # gauge couplings at the mass of the Z boson
    ('alem', r'$1/\alpha(M_Z)$', 'couplings', 127.914, .0600, 127.944, .014, .014, 1, '12_couplings', ['127.91(6)', '127.94(1)']),
    ('s2w', r'$\sin^2\theta_W(M_Z)$', 'couplings', .231069, .000104, .23122, .00004, .00004, 1, '12_couplings', ['0.2311(1)', '0.2312']),
    ('als', r'$\alpha_s(M_Z)$', 'couplings', .11891, .00063, .1180, .0009, .0009, 1, '12_couplings', ['0.1189(6)', '0.1180(9)']),
    # bosons and the top quark
    ('MW', r'$M_W$', 'bosons', 80.361, None, 80.3625, .0077, .0077, 1, '11_condensate', ['80.361', '80.3625\\pm0.0077']),
    ('Mt', r'$M_t$', 'bosons', 173.02, .37, 172.60, .27, .27, 1, '12_couplings', ['173.0(4)', '172.60(27)']),
    ('mH', r'$m_H$', 'bosons', 124.77, .35, 125.13, .11, .11, 1, '12_couplings', ['124.8(4)', '125.13(11)']),
    ('mix', r'$m_H-1.80\,M_t$', 'bosons', -186.08, math.hypot(.6, .24), -185.6, .5, .5, 0, '12_couplings', ['-186.1\\pm0.6\\pm0.2', '-185.6\\pm0.5']),
    # charged leptons
    ('m0', r'$\frac{2}{3}(m_e+m_\mu+m_\tau)$', 'leptons', 1255.41, None, 1255.40, .06, .06, 1, '13_leptons', ['1255.41', '1255.40(6)']),
    ('mue', r'$m_\mu/m_e$', 'leptons', 206.7683, .001, 206.7683, 0., 0., 1, '13_leptons', ['206.768(1)', '206.7683']),
    ('taumu', r'$m_\tau/m_\mu$', 'leptons', 16.8177, None, 16.8177, .0009, .0009, 1, '13_leptons', ['16.8177', '16.8177(9)']),
    # neutrinos
    ('dm31', r'$\Delta m^2_{31}$', 'neutrinos', 2.51, .01, 2.514, .015, .015, 1, '13_leptons', ['2.51(1)', '2.514(15)']),
    ('dm', r'$\Delta m^2_{21}/\Delta m^2_{31}$', 'neutrinos', .02944, None, .02964, .00033, .00033, 1, '13_leptons', ['0.02944', '0.02964(33)']),
    ('s12', r'$\sin^2\theta_{12}$', 'neutrinos', .3181, None, .3039, .0054, .0055, 1, '13_leptons', ['0.3181', '$0.3039^{+0.0054}_{-0.0055}$', '0.3036(64)']),
    ('s13', r'$\sin^2\theta_{13}$', 'neutrinos', .0223, None, .0224, .0005, .0006, 1, '13_leptons', ['0.0223', '0.0224^{+0.0005}_{-0.0006}']),
    ('s23', r'$\sin^2\theta_{23}$', 'neutrinos', .5, None, .480, .076, .015, 1, '13_leptons', ['0.480^{+0.076}_{-0.015}']),
    ('delta', r'$\delta$', 'neutrinos', 270., None, 207., 24., 38., 1, '13_leptons', ['(207^{+24}_{-38})^\\circ', '270^\\circ']),
    # quarks
    ('yb', r'$y_b$', 'quark masses', 1.63477274284, None, 1.630, .009, .009, 1, '14_quarks', ['1.635', '1.630(9)']),
    ('yc', r'$y_c$', 'quark masses', 3.54963953838, None, 3.56, .06, .06, 1, '14_quarks', ['3.550', '3.56(6)']),
    ('ys', r'$y_s$', 'quark masses', 3.0216231998, None, 3.06, .04, .04, 1, '14_quarks', ['3.022', '3.06(4)']),
    ('yd', r'$y_d$', 'quark masses', 1.53131355876, None, 1.54, .02, .02, 1, '14_quarks', ['1.531', '1.54(2)']),
    ('yu', r'$y_u$', 'quark masses', 6.98093162169, None, 7.04, .15, .15, 1, '14_quarks', ['6.98', '7.04(15)']),
    ('bs', r'$m_b/m_s$', 'quark masses', 54.1024685985, None, 54.07, .12, .12, 0, '14_quarks', ['54.10', '54.07(12)']),
    ('cs', r'$m_c/m_s$', 'quark masses', 11.7474592418, None, 11.73, .03, .03, 0, '14_quarks', ['11.75', '11.73(3)']),
    ('sl', r'$2m_s/(m_u+m_d)$', 'quark masses', 27.1069712985, None, 27.22, .08, .08, 0, '14_quarks', ['27.11', '27.22(8)']),
    ('ud', r'$m_u/m_d$', 'quark masses', 0.455878652803, None, .453, .013, .013, 0, '14_quarks', ['0.456', '0.453(13)']),
    ('Vus', r'$|V_{us}|$', 'quark mixing', 0.22445019186, None, .2252, .0007, .0007, 1, '14_quarks', ['0.22445', '0.2252(7)']),
    ('Vcb', r'$|V_{cb}|$', 'quark mixing', 0.041184273246, None, .0419, .0008, .0007, 1, '14_quarks', ['0.041184', '0.0419^{+0.0008}_{-0.0007}']),
    ('Vub', r'$|V_{ub}|$', 'quark mixing', 0.00377579091224, None, .00376, .00009, .00009, 1, '14_quarks', ['0.003776', '0.00376(9)']),
    ('gamma', r'$\gamma$', 'quark mixing', 63.4176858077, None, 66.4, 2.7, 2.8, 1, '14_quarks', ['63.42^\\circ', '66.4^{+2.7}_{-2.8}']),
    ('s2b', r'$\sin2\beta$', 'quark mixing', 0.729724244022, None, .710, .011, .011, 0, '14_quarks', ['0.730', '0.710(11)']),
    ('alpha', r'$\alpha$', 'quark mixing', 93.150673473, None, 84.1, 3.7, 3.0, 0, '14_quarks', ['93.15^\\circ', '84.1^{+3.7}_{-3.0}']),
    # inflation
    ('As', r'$A_s$', 'inflation', 2.12, None, 2.10, .03, .03, 1, '15_inflation', ['2.12\\times10^{-9}', '(2.10\\pm0.03)\\times10^{-9}']),
    ('ns', r'$n_s$', 'inflation', .9642, None, .9649, .0042, .0042, 1, '15_inflation', ['0.9642', '0.9649\\pm0.0042']),
    # scales of the gauge couplings
    ('M3', r'$1/R_3$', 'gauge couplings', 2.97, None, 2.80, math.hypot(.3, .2), math.hypot(.3, .2), 0, '12_couplings', ['2.97', '2.8(3)(2)']),
    ('MWR', r'$M_{W_R}$', 'gauge couplings', 7.05, None, 7.06, math.hypot(.4, .5), math.hypot(.4, .5), 0, '12_couplings', ['7.05', '7.1(4)(5)']),
    ('inva', r'$1/\alpha$', 'gauge couplings', 46.79, None, 46.79, math.hypot(.05, .05), math.hypot(.05, .05), 0, '12_couplings', ['46.79', '46.79(5)(5)']),
]
KEYS = ('key', 'label', 'group', 'calc', 'theory', 'meas', 'up', 'down', 'independent', 'chapter', 'strings')
R = [dict(zip(KEYS, r)) for r in R]
# differences as the chapters give them, from numbers with more digits than their tables
GIVEN = dict(As=.7)
for r in R:
    d = r['calc'] - r['meas']; r['error'] = math.hypot(r['up'] if d > 0 else r['down'], r['theory'] or 0); r['pull'] = d / r['error']
    if r['key'] in GIVEN: assert abs(GIVEN[r['key']] - r['pull']) < .12, r; r['pull'] = GIVEN[r['key']]
BY = {r['key']: r for r in R}

# masses in GeV for the overview, calculated and measured. Quarks except the top: Yukawa coupling at M_Z times 174.1 GeV (246.22/sqrt2); neutrinos: chapter 13,
# and the measured ones from Delta m^2_31 and sqrt(Delta m^2_21) from the measured ratio
V = 246.22 / math.sqrt(2); SUM = 1.5 * 1.25541; tm, me = 16.8177, 206.7683
E_ = SUM / (1 + me * (1 + tm))
MASSES = [('t', 173.0, 172.60, 0), ('H', 124.8, 125.13, 0), ('W', 80.361, 80.3625, 0), ('b', BY['yb']['calc'] * 1e-2 * V, 1.630e-2 * V, 0), (r'\tau', E_ * me * tm, 1.77693, 0), ('c', BY['yc']['calc'] * 1e-3 * V, 3.56e-3 * V, 0),
          (r'\mu', E_ * me, .1056583755, 0), ('s', BY['ys']['calc'] * 1e-4 * V, 3.06e-4 * V, 0), ('d', BY['yd']['calc'] * 1e-5 * V, 1.54e-5 * V, 0), ('u', BY['yu']['calc'] * 1e-6 * V, 7.04e-6 * V, 0), ('e', E_, .51099895e-3, 0),
          (r'\nu_3', 50.1e-12, 50.1e-12, 0), (r'\nu_2', 8.60e-12, 50.1e-12 * math.sqrt(.02964), 0)]
