"""Terms of second order in the curvature and the entropy of an entry (chapter 6, appendix on corrections to the action).
Wald entropy of a R^2 + b W^2 + c E_4 on horizons of Schwarzschild-de Sitter and of a charged hole. Run: python3 second_order_terms_check.py (a few seconds)"""
import sympy as sp

t, r, th, ph, M, H, Q = sp.symbols('t r theta phi M H Q', positive=True); a, b, c = sp.symbols('a b c', real=True)
X = [t, r, th, ph]


def excess(f):
    """Wald entropy beyond A/4G, at the root r of f (still symbolic): -2 pi A dL/dR_abcd eps_ab eps_cd"""
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2); gi = g.inv(); n = range(4)
    G = [[[sum(gi[i, l] * (sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in n) / 2 for k in n] for j in n] for i in n]
    up = lambda i, j, k, l: sp.diff(G[i][j][l], X[k]) - sp.diff(G[i][j][k], X[l]) + sum(G[i][k][m] * G[m][j][l] - G[i][l][m] * G[m][j][k] for m in n)
    Ric = sp.Matrix(4, 4, lambda j, l: sp.simplify(sum(up(i, j, i, l) for i in n))); R = sp.simplify(sum(gi[i, i] * Ric[i, i] for i in n))
    K = sp.simplify(g[0, 0] * up(0, 1, 0, 1))                        # R_trtr; eps_tr = 1, g_tt g_rr = -1
    P = sp.simplify(gi[0, 0] * Ric[0, 0] + gi[1, 1] * Ric[1, 1])      # trace of the Ricci tensor over t and r
    R2, Ric2, Riem2 = -4 * R, -2 * P, 8 * K                          # dL/dR_abcd eps eps for R^2, Ric^2, Riem^2
    W2, E4 = Riem2 - 2 * Ric2 + R2 / 3, Riem2 - 4 * Ric2 + R2
    return sp.simplify(-2 * sp.pi * 4 * sp.pi * r**2 * (a * R2 + b * W2 + c * E4)), R, P


f = 1 - 2 * M / r - H**2 * r**2; S, R, P = excess(f); S = sp.factor(sp.simplify(S.subs(M, r * (1 - H**2 * r**2) / 2))); x = H**2 * r**2
assert sp.simplify(S - (384 * sp.pi**2 * a * x + 64 * sp.pi**2 * b * (1 - x) + 64 * sp.pi**2 * c)) == 0
print('ok   body in de Sitter space: entropy beyond A/4G is 64 pi^2 [6 a x + b (1 - x) + c], x = H^2 r^2')
sol = sp.solve(sp.Poly(sp.expand(S / sp.pi**2), H).coeffs(), [b, c], dict=True)[0]; assert sol == {b: 6 * a, c: -6 * a}
print('ok   it vanishes at every radius only for b = 6a, c = -6a, the square of the traceless Ricci tensor')
S, R, P = excess(1 - 2 * M / r + Q**2 / r**2); S = sp.simplify(S.subs(M, r * (1 + Q**2 / r**2) / 2).subs({b: 6 * a, c: -6 * a}))
assert R == 0 and sp.simplify(S / a) != 0 and sp.simplify(S * r**2 / (a * Q**2 * sp.pi**2)).is_number
print('ok   on the horizon of a charged hole this one gives', S, ': with the same entropy for each entry there, a = b = c = 0')
