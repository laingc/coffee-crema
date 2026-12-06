"""Continuous access to a spacetime of slices.

The spin-2 evolution records slices of three kinds (all in diagonal-gauge
coordinates (r, t), with rh = 1 - r):

* phase 0, horizontal gauge: the slices are t = tau (1 + rh) for tau in
  [-1, 0], straight lines through the origin;
* phase 1, diagonal gauge: t = tau for tau in [0, 1] on r in [r_min, 1];
* phase 2, grid fitted to I+: t = tau for tau > 1 on r in [r_min, 2 - tau].

So every point of the domain lies on exactly one slice, labelled by its clock
tau, and fields are interpolated linearly between neighbouring slices.
"""

from __future__ import annotations

import numpy as np

from .io import Spacetime


def slice_clock(st: Spacetime):
    """The clock tau of each slice (see the module docstring)."""
    tilted = st.phase == 0
    return np.where(tilted, st.t[:, -1], st.t[:, 0]).astype(float)


def point_clock(r, t):
    """The clock tau of the slice through the point (r, t)."""
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    rh = 1.0 - r
    return np.where(t < 0, t / (1.0 + rh), t)


class SpacetimeField:
    def __init__(self, st: Spacetime):
        self.st = st
        self.tau = slice_clock(st)
        order = np.argsort(self.tau, kind="stable")
        if np.any(order != np.arange(len(order))):
            raise ValueError("slices are not in clock order")
        self.r_min = st.r_min
        self._norm = None

    def component(self, k):
        """psi_k on every slice, (ns, N); k = "norm" gives (sum_k psi_k^2)^(1/2)."""
        if k == "norm":
            if self._norm is None:
                self._norm = np.sqrt(np.sum(self.st.psi**2, axis=1))
            return self._norm
        return self.st.psi[:, int(k)]

    @property
    def tau_start(self):
        return float(self.tau[0])

    @property
    def tau_end(self):
        return float(self.tau[-1])

    def phase_at(self, tau):
        j = int(np.clip(np.searchsorted(self.tau, tau, side="right") - 1, 0, len(self.tau) - 1))
        return int(self.st.phase[j])

    def _bracket(self, tau):
        tau = np.asarray(tau, dtype=float)
        j = np.clip(np.searchsorted(self.tau, tau, side="right"), 1, len(self.tau) - 1)
        t0, t1 = self.tau[j - 1], self.tau[j]
        w = np.clip((tau - t0) / np.where(t1 > t0, t1 - t0, 1.0), 0.0, 1.0)
        return j, w

    def _interp_slice(self, i, k, r):
        return np.interp(r, self.st.r[i], self.component(k)[i], left=np.nan, right=np.nan)

    def profile(self, tau, k, r):
        """psi_k on the slice tau, at the points r (NaN outside the slice)."""
        tau = float(np.clip(tau, self.tau_start, self.tau_end))
        j, w = self._bracket(tau)
        j, w = int(j), float(w)
        v0 = self._interp_slice(j - 1, k, r)
        v1 = self._interp_slice(j, k, r)
        out = (1 - w) * v0 + w * v1
        out = np.where(np.isnan(v0), v1, out)
        return np.where(np.isnan(v1), np.where(np.isnan(v0), np.nan, v0), out)

    def sample(self, k, r, t):
        """psi_k at arbitrary points (r, t) of the domain (NaN outside it or
        outside the evolved region)."""
        r = np.asarray(r, dtype=float)
        t = np.asarray(t, dtype=float)
        shape = np.broadcast(r, t).shape
        r = np.broadcast_to(r, shape).ravel()
        tau = np.broadcast_to(point_clock(r, np.broadcast_to(t, shape).ravel()), r.shape)
        out = np.full(r.shape, np.nan)
        ok = (tau >= self.tau_start) & (tau <= self.tau_end)
        if not ok.any():
            return out.reshape(shape)
        idx = np.nonzero(ok)[0]
        j, w = self._bracket(tau[idx])
        order = np.argsort(j, kind="stable")
        idx, j, w = idx[order], j[order], w[order]
        bounds = np.flatnonzero(np.diff(j)) + 1
        for seg in np.split(np.arange(len(idx)), bounds):
            if seg.size == 0:
                continue
            jj = int(j[seg[0]])
            rr = r[idx[seg]]
            v0 = self._interp_slice(jj - 1, k, rr)
            v1 = self._interp_slice(jj, k, rr)
            ww = w[seg]
            v = (1 - ww) * v0 + ww * v1
            v = np.where(np.isnan(v0), v1, np.where(np.isnan(v1), v0, v))
            out[idx[seg]] = v
        return out.reshape(shape)

    def slice_curve(self, tau, n=400):
        """The slice tau as a curve (r, t) in the diagram."""
        r_top = 1.0 if tau <= 1.0 else 2.0 - tau
        r = np.linspace(self.r_min, r_top, n)
        if tau <= 0:
            return r, tau * (2.0 - r)
        return r, np.full_like(r, tau)

    def r_range(self, tau):
        return self.r_min, (1.0 if tau <= 1.0 else 2.0 - tau)

    def limit(self, k, quantile=0.999):
        v = np.abs(self.component(k))
        v = v[np.isfinite(v)]
        lim = float(np.quantile(v, quantile)) if v.size else 1.0
        return lim if lim > 0 else 1.0
