"""Physics helpers for the linearised spin-2 field of arXiv:2608.01541.

The evolution in COFFEE's ``systems/LinearisedSpin2`` evolves one (l, m = 0)
mode of the five components psi_0 ... psi_4 on a radial grid r in
[r_min, 1], with rh = 1 - r. In the diagonal gauge:

* the cylinder at spatial infinity is r = 1 (rh = 0), for -1 < t < 1;
* future null infinity I+ is t = 2 - r = 1 + rh, past null infinity I- is
  t = -(1 + rh);
* r = r_min is an artificial timelike boundary.

psi_k has spin weight 2 - k, so its angular dependence is the spin-weighted
spherical harmonic  _{2-k}Y_{l0}(theta).
"""

from __future__ import annotations

from math import factorial, pi, sqrt

import numpy as np


def spin_weight(k):
    """Spin weight of psi_k."""
    return 2 - k


def wigner_d(l, mp, m, beta):
    """Wigner's small d-matrix element d^l_{mp, m}(beta)."""
    beta = np.asarray(beta, dtype=float)
    c, s = np.cos(beta / 2), np.sin(beta / 2)
    pref = sqrt(factorial(l + m) * factorial(l - m) * factorial(l + mp) * factorial(l - mp))
    out = np.zeros_like(beta)
    for k in range(max(0, m - mp), min(l + m, l - mp) + 1):
        den = factorial(l + m - k) * factorial(k) * factorial(l - k - mp) * factorial(k - m + mp)
        out = out + (-1) ** (k - m + mp) / den * c ** (2 * l - 2 * k + m - mp) * s ** (
            2 * k - m + mp
        )
    return pref * out


def swsh(s, l, theta):
    """The axisymmetric spin-weighted spherical harmonic  _sY_{l0}(theta).

    Convention: _sY_{lm} = (-1)^s sqrt((2l+1)/(4 pi)) d^l_{m,-s}(theta) e^{i m phi},
    which gives the ordinary Y_{l0} for s = 0. Normalised to 1 on the sphere.
    """
    if l < abs(s):
        return np.zeros_like(np.asarray(theta, dtype=float))
    return (-1) ** s * sqrt((2 * l + 1) / (4 * pi)) * wigner_d(l, 0, -s, theta)


class Conformal:
    """The geometry of the conformal diagram for a given r_min (diagonal gauge)."""

    def __init__(self, r_min=-2.0):
        self.r_min = float(r_min)

    def scri_plus(self, r):
        return 2.0 - np.asarray(r, dtype=float)

    def scri_minus(self, r):
        return -(2.0 - np.asarray(r, dtype=float))

    def contains(self, r, t, tol=1e-9):
        r, t = np.asarray(r, dtype=float), np.asarray(t, dtype=float)
        return (
            (r >= self.r_min - tol)
            & (r <= 1 + tol)
            & (t <= self.scri_plus(r) + tol)
            & (t >= self.scri_minus(r) - tol)
        )

    @property
    def t_max(self):
        return 2.0 - self.r_min

    def outline(self, n=200):
        """Closed outline of the domain: (r, t) arrays, anticlockwise."""
        r = np.linspace(self.r_min, 1.0, n)
        top = np.stack([r[::-1], self.scri_plus(r[::-1])])
        left = np.array([[self.r_min, self.r_min], [self.t_max, -self.t_max]])
        bottom = np.stack([r, self.scri_minus(r)])
        right = np.array([[1.0, 1.0], [-1.0, 1.0]])
        return np.concatenate([top, left, bottom, right], axis=1)


def display_radius(r, r_min, inner=0.18, outer=1.0):
    """Maps r in [r_min, 1] to a display radius: the cylinder (spatial
    infinity, r = 1) is the outer circle, the inner boundary the inner one."""
    u = (np.asarray(r, dtype=float) - r_min) / (1.0 - r_min)
    return inner + (outer - inner) * u


def radius_to_r(d, r_min, inner=0.18, outer=1.0):
    return r_min + (np.asarray(d, dtype=float) - inner) / (outer - inner) * (1.0 - r_min)


def meridional_image(profile, r, k, l, r_min, size=512, inner=0.18, outer=1.0):
    """psi_k on a meridional plane through the symmetry axis.

    profile: the mode amplitude psi_k(r) on the (increasing) grid r.
    Returns an image (size, size) over [-outer, outer]^2 with NaN outside the
    slice: the value at distance d from the centre and polar angle theta is
    profile(r(d)) * _{2-k}Y_{l0}(theta). The axis of symmetry is vertical.
    """
    x = np.linspace(-outer, outer, size)
    X, Z = np.meshgrid(x, x[::-1])
    D = np.hypot(X, Z)
    theta = np.arctan2(np.abs(X), Z)
    rr = radius_to_r(D, r_min, inner, outer)
    r = np.asarray(r, dtype=float)
    p = np.asarray(profile, dtype=float)
    vals = np.interp(rr, r, p, left=np.nan, right=np.nan)
    inside = (D >= inner) & (rr >= r[0]) & (rr <= r[-1])
    img = np.where(inside, vals * swsh(spin_weight(k), l, theta), np.nan)
    return img
