"""Generators of SU(2); used by gauge.py"""
import numpy as np
from math import sqrt

S2 = [np.array(m) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def su2(l):
    """generators of SU(2) in dimension l"""
    m = np.arange(l - 1, -l, -2) / 2; j = (l - 1) / 2; p = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return (p + p.T) / 2, (p - p.T) / 2j, np.diag(m)
