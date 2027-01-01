"""Consecutive limiting layers in a homogeneous Schwarzschild interior.

Lengths in units of 1/mu.  Quadrature of null rays checks the local
matching equation without integrating from the far future. Run directly.
"""
from mpmath import mp

mp.dps = 60
a = 1 / mp.sqrt(3)
b = mp.mpf(1) / 3


def H(v):
    return mp.log1p(1/v**2) - 1/(1+v**2)


def transit(R, v):
    return 2*R/(1+v**2)**2


def critical(R):
    """Use the decreasing side of v dt/dv, the minimum of the layer."""
    assert transit(R, a)*a > b
    c = (6*R)**b
    return mp.findroot(lambda x: x*transit(R, x) - b, (c*mp.mpf('.98'), c))


def D(R):
    c = critical(R)
    return b/c-R*H(c)


def W(R, v):
    return v*(R*H(v)+D(R))


def after(R, v):
    u = b/v
    return R*(1+u*u)/(1+v*v), u


def gap(R, v, excess=0):
    S, u = after(R, v)
    return W(R, v)-W(S, u)-u*excess


def match(R, excess=0):
    c = critical(R)
    # Choose the root *after* the minimum of the incoming width.
    assert gap(R, c, excess) < 0
    v = mp.findroot(lambda x: gap(R, x, excess), (c, 2*c))
    S, u = after(R, v)
    assert c < v and u < mp.mpf('.1') and critical(S) > a                 # the light paths alone; whether coupled pairs can join at the second turn is tested in last_turn_check.py
    return v


def rays(R, start, end, size):
    """Propagate a width backward with dw/dt = (d ln v /dt) w - 1."""
    # Split the path at logarithmic intervals for arbitrarily large falls.
    lo, hi = mp.log(start), mp.log(end)
    n = max(1, int(hi-lo)+1)
    points = [lo+(hi-lo)*j/n for j in range(n+1)]
    return start*(size/end+mp.quad(lambda z: transit(R, mp.exp(z)), points))


def check(R):
    c, v = critical(R), match(R)
    S, u = after(R, v)
    radius = R/(1+v*v)
    k = (3*v*v-1)/(12*mp.pi*radius*v)
    assert abs(mp.diff(lambda z: W(R, z), c)) < mp.mpf('1e-35')
    assert abs(W(R, c)-b) < mp.mpf('1e-35')
    for delta in ('-0.001', '0', '0.001'):
        z = v*(1+mp.mpf(delta))
        S1, u1 = after(R, z)
        edge = rays(S1, u1, critical(S1), b)
        current = rays(R, c, z, edge)
        # Later reflection violates the bound at c. For earlier
        # reflection the integration constant is larger on the entire arc.
        difference = current-b
        assert abs(difference+c*gap(R, z)/z) < mp.mpf('1e-34')
        if delta == '0':
            assert abs(difference) < mp.mpf('1e-34')
        else:
            assert difference*mp.mpf(delta) < 0
    # Change only the outgoing optical integration constant by D(S).
    # At a fixed proposed turn its incoming effect is 1/(3 v^2) as large.
    extra = D(S)
    later = match(R, extra)
    assert later > v and (1+v*v)/(1+later*later) < 1
    assert abs(-gap(R, v, extra)/v - extra/(3*v*v)) < mp.mpf('1e-35')
    # A recorded material volume, unlike the layer, is monotone.
    def volume(z):
        return z*(R/(1+z*z))**2
    assert volume(c) > volume(v) > volume(later)
    assert abs(mp.diff(volume, v)/volume(v)/transit(R, v)
               + 6*mp.pi*k) < mp.mpf('1e-35')
    print("R, r, k, shift in r/r from extra optical length:",
          *(mp.nstr(value, 12) for value in (R, radius, k, (1+v*v)/(1+later*later)-1)))
    return radius, k


if __name__ == '__main__':
    r, k = check(mp.mpf('2953.25') / mp.mpf('6.658e-30'))
    assert abs(r/mp.mpf('6.77934e9')-1) < mp.mpf('1e-6')
    assert abs(k-mp.mpf('3.00253')) < mp.mpf('1e-6')
    for R in ('6.8e9', '1e6', '1e4'):
        check(mp.mpf(R))
