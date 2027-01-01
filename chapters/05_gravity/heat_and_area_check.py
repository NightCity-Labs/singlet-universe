"""Heat and area of one horizon for the same state of a free conformal scalar field: the lowest wave of the three-sphere, with N = <a+a> and M = <a^2>.
The heat through the past cone of the hemisphere, in units of T, is (4N/3)(1 - cos^4) and does not depend on M. The change of the area that the window reads
goes with cos^2(t) <phi^2>, which does. Two states with one heat have changes of opposite sign, and a mixture has none."""
import numpy as np
from scipy.integrate import quad
V, start = 2 * np.pi**2, -.2


def reading(N, M):
    square = lambda t: (N + (M * np.exp(-2j * t)).real) / V                       # <phi^2>, and of its time derivative; both above the vacuum
    rate = lambda t: (N - (M * np.exp(-2j * t)).real) / V
    second = lambda t: -4 * (M * np.exp(-2j * t)).real / V
    density = lambda t: (rate(t) + square(t)) / 2
    pressure = lambda t: rate(t) / 2 - second(t) / 6 - square(t) / 6               # improved tensor on the static sphere
    boost = lambda t: -np.sin(t) * np.cos(t)                                      # on the cone chi = pi/2 + t
    heat = 2 * np.pi * quad(lambda t: 4 * np.pi * np.cos(t)**2 * (density(t) + pressure(t)) * boost(t), start, 0)[0]
    return heat, V * (square(0) - np.cos(start)**2 * square(start))


N, M = 2 / 3, 2 / 3                                                               # sqrt(2/3)|0> +- sqrt(1/3)|2>
plus, minus = reading(N, M), reading(N, -M); w = -minus[1] / (plus[1] - minus[1])
print('heat/T, change of the area reading (own units): plus %.8f %+.5f, minus %.8f %+.5f' % (*plus, *minus))
print('a mixture with %.4f of the first has the same heat and no change' % w)
assert abs(plus[0] - minus[0]) < 1e-12 and abs(plus[0] - 4 * N / 3 * (1 - np.cos(start)**4)) < 1e-12 and plus[1] > 0 > minus[1]
