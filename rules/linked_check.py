"""Independent identities, regressions and convergence checks for linked.py."""
from math import exp, log, pi, sqrt
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import linked as l


class LinkedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.central = l.solve(downstream=True)
        cls.obs = cls.central['observables']
        cls.detail = cls.central['details']

    def test_scales_and_conventions(self):
        self.assertAlmostEqual(l.MW, l.M4**3/(l.U*l.MP**2), places=11)
        self.assertAlmostEqual(l.N2, l.ms.N2, places=12)
        self.assertAlmostEqual((383/405)**.25/sqrt(1+24.8/(4*pi*l.N2)), l.ms.SIX, places=3)
        fit, yl, mw = l.weak.interpolate([172.5, 125.25, .1179, 91.1876, .02766, 4.18, 1.27],
                                          l.weak.POLES)
        np.testing.assert_allclose(yl, l.weak.YREF, rtol=1e-14)
        self.assertAlmostEqual(mw, 80.352476)
        self.assertAlmostEqual(fit[4], .0153349059085)
        self.assertAlmostEqual(fit[6], .00336181598480)

    def test_projection(self):
        r, s = sqrt(3), sqrt(2)
        a, b = .5+r/(4*s), 1-r/(2*s)
        light = np.array([[a,-.25,-a],[-.25,b,.25],[-a,.25,a]])
        eig, vec = np.linalg.eigh(light)
        self.assertLess(abs(eig[0]), 1e-14)
        eig[0] = 0
        dirac = (vec*np.sqrt(eig))@vec.T
        t = l.quarks.minus
        ratio = np.vdot(t, dirac@t).real/sqrt(eig[-1])
        self.assertAlmostEqual(ratio, l.NU_PROJECTION, places=13)
        self.assertAlmostEqual(self.detail['ntt']/self.detail['nu3'], ratio)
        self.assertLess(abs(self.detail['trace_residual']), 1e-12)

    def test_matching(self):
        b = l.high(l.Prescription())[0](l.R)
        d = self.detail
        self.assertAlmostEqual(d['cq'], 3.57639365, places=6)
        self.assertLess(abs(d['quartic_residual']), 2e-12)
        self.assertGreater(d['d_residual_dc'], .0002)
        self.assertAlmostEqual(d['c1']-d['cq'], l.ms.yukawa()[1]-l.ms.yukawa()[0])
        q, t = b[4]**2, d['yt']**2
        # Independently integrate the two subtracted terms in ln(k^2/R^2).
        def f(x):
            z, step = 1/(1+exp(x)), float(x < 1)
            return (q+(t-q)*z)**2 - (q+(t-q)*step)**2 + (q*(1-z))**2 - (q*(1-step))**2
        jump = 3*l.K*quad(f, -50, 50, points=[1.], epsabs=1e-12)[0]
        self.assertAlmostEqual(jump, d['jump'], places=13)
        D = 1+1/(1+b[2]**2/(1.5*b[0]**2))
        A = l.K*b[2]**4*(2+D**2)/16
        self.assertAlmostEqual(d['lambda_minus']-A+4.5*l.K*t*t, -6*l.K*(q-t/2)**2, places=12)

    def test_original_chapter_and_bound(self):
        # Measured low inputs only in this isolated control.
        old = l.ms.from_above()
        np.testing.assert_allclose([old['mt'],old['mh']], [173.021843,124.770327],
                                   atol=2e-6, rtol=0)
        def boundary(mh):
            x = l.cp.run_sm(l.cp.at_200(172.60, mh), 200., l.MR)(l.R)
            invb = (l.cp.inverse(x[0])+1/(10*pi)-.6*l.cp.inverse(x[1]))/.4
            D = 1+1/(1+x[1]**2*invb/(6*pi))
            return x[6]-l.K*x[1]**4/16*(2+D**2)+4.5*l.K*x[3]**4
        self.assertAlmostEqual(brentq(boundary,124.,125.), 124.75665, places=4)

    def test_no_double_counting(self):
        # The aligned, rank-one limit must reproduce the existing scalar beta functions.
        def diag(y):
            return np.diag([0.,0.,y]).ravel()
        for x in [l.cp.at_200(173,125), np.array([.50,.56,.63,.52,.008,.01,-.002])]:
            y = np.r_[x[:3], x[6], diag(x[3]), diag(x[4]), diag(x[5])].astype(complex)
            for n in (2,3):
                r = l.beta(0,y,n)[[0,1,2,12,21,30,3]].real
                np.testing.assert_allclose(r,l.cp.sm_slope(0,x,n),atol=2e-14,rtol=0)

    def test_consistency(self):
        self.assertLess(self.detail['fixed_point_error'], 3e-10)
        self.assertLess(self.detail['weak_residual'], 2e-8)
        self.assertAlmostEqual(self.obs['Vus'], .22444936, places=7)
        self.assertAlmostEqual(self.obs['Mt'], 173.28115, places=4)
        self.assertAlmostEqual(self.obs['mH'], 125.33628, places=4)
        self.assertAlmostEqual(self.obs['dm'], 17-12*sqrt(2), places=13)
        self.assertAlmostEqual((1-self.obs['s12'])*(1-self.obs['s13']), 2/3, places=13)
        self.assertAlmostEqual(self.obs['As'],2.12124,places=4)
        table = l.comparisons(self.obs)
        self.assertEqual(len(table), 36)
        self.assertEqual(sum(r['counted'] for r in table.values()),26)
        self.assertIsNone(table['mue']['in_experimental_errors'])

    def test_chapter_tables(self):
        comparison = (l.ROOT/'chapters/20_comparison/chapter.tex').read_text()
        joint = comparison.split(r'\label{sec:joint}')[1].split(r'\end{tabular}')[0]
        for k, digits in [('Mt',2),('mH',2),('als',5),('mue',5),('dm31',3),
                          ('Vus',6),('Vcb',6),('Vub',6)]:
            self.assertIn(f'& {self.obs[k]:.{digits}f}' + r'\\', joint)
        for k in ('Vus', 'Vcb', 'Vub'):
            separate = l.comparisons(self.obs)[k]['chapter']
            self.assertIn(f'& {separate:.6f} & {self.obs[k]:.6f}' + r'\\', joint)
        primary = [r for r in l.comparisons(self.obs).values() if r['counted']]
        count = sum(abs(r['fractional_difference']) < .01 for r in primary)
        self.assertIn(f'{count} of the {len(primary)} central values', comparison)
        remaining = [row for key, row in l.comparisons(self.obs).items()
                     if row['counted'] and key not in ('alem', 's2w')]
        close = sum(abs(row['fractional_difference']) < .01 for row in remaining)
        self.assertIn(f'{close} of {len(remaining)} below one percent', comparison)
        self.assertIn(f"{self.central['cosmology']['H_Lambda_km_s_Mpc']:.2f}", comparison)
        masses = (l.ROOT/'chapters/12_couplings/chapter.tex').read_text()
        linked = masses.split(r'\label{sec:linked}')[1].split(r'\section{')[0]
        for k, digits in [('cq',5), ('yq',6), ('d_residual_dc',6)]:
            self.assertIn(f'{self.detail[k]:.{digits}f}', linked)
        for k in ('Mt', 'mH'):
            self.assertIn(f'{self.obs[k]:.2f}', linked)

    def test_light_quark_singular_values(self):
        # Recover an exactly specified hierarchy after complex basis changes.
        # Squaring the matrix before diagonalization loses precision here.
        unitary = np.fft.fft(np.eye(3))/sqrt(3)
        yu = np.array([7.e-6, .00356, .97])
        yd = np.array([1.54e-5, .000306, .0163])
        up = (unitary*yu) @ unitary.T
        down = (unitary*yd) @ unitary.conj().T
        u, d, mix = l.quarks.ckm(up, down)
        np.testing.assert_allclose(u, yu, rtol=1e-9, atol=0)
        np.testing.assert_allclose(d, yd, rtol=1e-9, atol=0)
        self.assertLess(mix['Vus'], 1e-10)

    def test_return_and_shared_inputs(self):
        partial = l.solve(l.Prescription(overlap=.99))['observables']
        self.assertAlmostEqual(partial['Vus'], .22240662, places=7)
        leading = l.solve(l.Prescription(leading=True))['observables']
        self.assertAlmostEqual(leading['Vus'], .22501723, places=7)
        fixed = l.solve(l.Prescription(fixed_qed=True))['observables']
        self.assertAlmostEqual(fixed['mue'], 206.768281, places=5)
        self.assertLess(self.obs['mue'], fixed['mue']-.001)
        self.assertEqual(len(list(l.variations())), 36)

    def test_second_solver(self):
        other = l.solve(l.Prescription(method='RK45', tol=5.e-11), seed=1.20)
        delta = {k: abs(x-self.obs[k]) for k,x in other['observables'].items()}
        print('Integrator and seed changes', {k: float(delta[k]) for k in ('Mt','mH','Vus','mue')})
        for k in ('Mt','mH'):
            self.assertLess(delta[k],2e-6)
        self.assertLess(delta['Vus'],2e-9)
        self.assertLess(delta['mue'],2e-7)


if __name__ == '__main__':
    unittest.main(verbosity=2)
