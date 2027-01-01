"""The missing states with every beginning of a loop derived: chapter 12, Appendix "Threshold corrections".

missing_states.py has the count of the pairs with free energies. Here they are fixed. A loop with a missing state needs a closed set of pairs beside its line, 1/R_3 more than the line has: 1 in the loops
of the forces, 5/2 on a quark, 4 on the light field. The energy of the force is a mass of a turned state where both states of a loop lie between blocks of one type, that is in the loops of the light vectors,
and not in a loop with a state between blocks of different type. All missing states are then massless on a quark and on the light field. The six vectors have 0.986 as particles and 0.966 in the Lagrangian,
and the second order of the forces at M_3 is included. The names are those of missing_states.py; end is the common scale of all beginnings, the radius of a frame."""
import math
import numpy as np
import missing_states as old
from missing_states import *

SIX = .966
SHIFT = 4 * math.pi / math.sqrt(3)                                           # squared mass of a turned state on its shell over the one in the Lagrangian, less 1, in units of C alpha/4 pi
OTHERS = (.0181, -.0171, -.0171, -.0118)                                     # second order of the forces at M_3 in 1/alpha_i without this shift and without the mixed loops
ORDER = tuple(o + 3 * c / (2 * PI) * c / 2 * SHIFT / (4 * PI * N2) for o, c in zip(OTHERS, (4, 2, 2, 4)))
MISSING = (-39 / 8, -3 / 2)                                                  # weights of all missing pairs on the line of a quark and on the light field, the opposite of the allowed ones
CF, CX = {'quark': 11 / 8, 'unit': 3 / 8}, {'quark': 1 / 2, 'unit': 3 / 2}
OPEN_START, OPEN_ORDER = .55, (.0343, -.0021, -.0021, .0343)                 # what is left open: how the energy of the force ends in the mixed loops. Half of the range of the start, half of the mixed loops in the second order
pair = lambda e: 2 - 2 * math.log(e)


def begins(s=1.): return 2.5 * s, 4 * s


def yukawa(turned=TURNED, end=END, six=SIX):
    """corrections of y_q and y_1 at M_3 in units of g^2/16 pi^2"""
    q, h = begins(end); return tuple(CF[k] - 3 / 4 + CX[k] * (7 / 2 - 6 * math.log(six)) + MISSING[0] * pair(q) + MISSING[1] * pair(h) for k in ('quark', 'unit'))


def with_the_energy(upto=math.inf, turned=TURNED, end=END, six=SIX, first=None, second=None):
    """the start of a quark if a turned state has the energy of the force in the mixed loops as well, up to the energy upto. The pairs then begin at the energy of a pair at rest, 2.280 and 3.507"""
    q, h = begins(end); rest = lambda k: k / 2 + math.hypot(k / 2, turned); a, b = (first or rest(1.5 * end)), (second or rest(3 * end)); part = lambda e: pair(e) - turned**2 * max(0., 1 / e**2 - 1 / upto**2)
    return CF['quark'] - 3 / 4 + CX['quark'] * (7 / 2 - 6 * math.log(six)) + 9 / 8 * pair(q) + pair(h) / 2 - 6 * part(a) - 2 * part(b)


FIELD = lambda end=END: -3 / 4 + 19 / 4 * (2 * math.log(begins(end)[1]) - 2)
def value(turned=TURNED, end=END, alpha=1 / N2):
    """the value of the light field at M_3 in the Landau gauge over v_L. The missing states have the weight -19/4 for each ln mu^2 on this line and begin at 4/R_3"""
    return 1 - FIELD(end) * 4 * PI * alpha * K


def gauge(turned=TURNED, end=END, six=SIX): return old.gauge(turned, end, six) - np.array(ORDER)


def _shift(turned, end, six, start, shift):
    a, b = yukawa(turned, end, six), old.yukawa(turned, end, six); return tuple(x - y + start + z for x, y, z in zip(a, b, shift))


def full(turned=TURNED, end=END, six=SIX, extra=(0., 0., 0., 0.), start_=0., shift=(0., 0.), **k):
    return old.full(turned=turned, end=end, six=six, extra=tuple(np.array(ORDER) + extra), shift=_shift(turned, end, six, start_, shift), **k)


def from_above(turned=TURNED, end=END, six=SIX, extra=(0., 0., 0., 0.), start_=0., shift=(0., 0.), **k):
    return old.from_above(turned=turned, end=end, six=six, extra=tuple(np.array(ORDER) + extra), shift=_shift(turned, end, six, start_, shift), **k)


def agreed(model=full, **k):
    """the start of a quark for which the quartic coupling from M_3 is the one of the condensate, in units of g^2/16 pi^2"""
    f = lambda x: (lambda o: o['lam_up'] - quartic_from_the_condensate(o))(model(start_=x, **k)); x, y = 0., f(0.); u = -y / 2e-4; v = f(u)
    for _ in range(12):
        if abs(v) < 1e-9: break
        x, y, u = u, v, u - v * (u - x) / (v - y); v = f(u)
    return dict(model(start_=u, **k), start=yukawa()[0] + u)


if __name__ == '__main__':
    print('start', np.round(yukawa(), 3), 'with the energy up to 3.6 and everywhere', round(with_the_energy(3.6), 2), round(with_the_energy(), 2), 'second order', np.round(ORDER, 4), 'Delta', gauge().round(4), 'field', round(FIELD(), 2), round(value(), 4))
    for n, o in (('from the measured forces', full()), ('from the Planck mass', from_above())): print(f"{n}: Mt {o['mt']:.2f}  mH {o['mh']:.2f}")
