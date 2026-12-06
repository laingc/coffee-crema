"""Animated panels. Each panel draws into one matplotlib Axes and has an
``update(tau)`` method that moves it to the slice with clock tau."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, Polygon

from . import style
from .field import SpacetimeField, point_clock
from .physics import Conformal, display_radius, radius_to_r, spin_weight, swsh

CREAM = "#f4e9d8"


def stretch(x, lim, decades=None, gamma=0.65):
    """Scales x by lim into [-1, 1] (or [0, 1] for x >= 0).

    decades: if given, an asinh stretch that keeps that many decades of
    amplitude visible (faint waves stay faintly lit instead of vanishing);
    otherwise a power law with exponent gamma. Values beyond lim pass a soft
    shoulder instead of a hard clip.
    """
    x = np.asarray(x, dtype=float)
    if decades:
        eps = lim * 10.0 ** (-decades)
        y = np.arcsinh(x / eps) / np.arcsinh(lim / eps)
    else:
        y = np.sign(x) * np.abs(x / lim) ** gamma
    k = 1.3
    return np.nan_to_num(np.clip(np.tanh(k * y) / np.tanh(k), -1, 1))


def colourise(values, lim, cmap=None, decades=None, gamma=0.65):
    """Signed values -> RGB with the diverging map (espresso)."""
    cmap = cmap or style.cmap("espresso")
    return cmap(0.5 * (stretch(values, lim, decades, gamma) + 1))[..., :3]


def colourise_magnitude(values, lim, cmap=None, decades=3.0, gamma=0.65):
    """Magnitudes (>= 0) -> RGB with the sequential map (crema)."""
    cmap = cmap or style.cmap("crema")
    return cmap(np.clip(stretch(np.abs(values), lim, decades, gamma), 0, 1))[..., :3]


def downsampled_bloom(rgb, factor=2, **kw):
    """style.bloom on a downsampled copy, added back at full size."""
    from scipy.ndimage import zoom

    if factor <= 1:
        return style.bloom(rgb, **kw)
    h, w, _ = rgb.shape
    h2, w2 = h // factor, w // factor
    small = rgb[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, 3).mean((1, 3))
    sig = tuple(s / factor for s in kw.pop("sigmas", (3.0, 12.0, 36.0)))
    glowed = style.bloom(small, sigmas=sig, **kw)
    extra = zoom(glowed - small, (h / h2, w / w2, 1), order=1)
    return np.clip(1 - (1 - rgb) * (1 - np.clip(extra, 0, 1)), 0, 1)


class ScaleKey:
    """A thin colour bar for a magnitude map, with ticks at powers of ten."""

    def __init__(self, ax, lim, decades=3.0, label=None):
        u = np.linspace(0, 1, 512)
        # Invert the stretch numerically: value at each position along the bar.
        v = np.geomspace(lim * 10.0 ** (-decades - 1), lim * 1.5, 4096)
        pos = stretch(v, lim, decades)
        values = np.interp(u, pos, v)
        rgb = colourise_magnitude(values, lim, decades=decades)
        ax.imshow(
            style.to_uint8(rgb[None, :, :]),
            aspect="auto",
            extent=(0, 1, 0, 1),
            interpolation="bilinear",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        exps = range(int(np.ceil(np.log10(lim) - decades)), int(np.floor(np.log10(lim))) + 1)
        ticks = [10.0**e for e in exps]
        ax.set_xticks([float(stretch(t, lim, decades)) for t in ticks])
        ax.set_xticklabels(["%g" % t for t in ticks])
        ax.tick_params(axis="x", length=3, pad=3, labelsize=8, colors=style.TEXT_DIM)
        if label:
            ax.set_title(label, fontsize=10, color=style.TEXT_DIM, loc="left", pad=6)


def _hide_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


class DiagramPanel:
    """The conformal diagram of the evolution, painted up to the current slice.

    orientation "horizontal": time runs left to right, the cylinder at
    spatial infinity is the top edge. "vertical": time runs upwards, the
    cylinder is the right edge (the usual Penrose-diagram orientation).
    """

    def __init__(
        self,
        ax,
        field: SpacetimeField,
        k=4,
        orientation="horizontal",
        width_px=1600,
        gamma=0.65,
        lim=None,
        labels=True,
        null_grid=True,
        bloom=True,
        decades=None,
    ):
        self.ax, self.field, self.k = ax, field, k
        self.horizontal = orientation == "horizontal"
        self.bloom = bloom
        r_min = field.r_min
        geo = self.geo = Conformal(r_min)
        tmax = geo.t_max
        span_r = 1.0 - r_min
        if self.horizontal:
            nx = int(width_px)
            ny = max(int(round(nx * span_r / (2 * tmax))), 8)
            T, R = np.meshgrid(np.linspace(-tmax, tmax, nx), np.linspace(1.0, r_min, ny))
            extent = (-tmax, tmax, r_min, 1.0)
        else:
            ny = int(width_px)
            nx = max(int(round(ny * span_r / (2 * tmax))), 8)
            R, T = np.meshgrid(np.linspace(r_min, 1.0, nx), np.linspace(tmax, -tmax, ny))
            extent = (r_min, 1.0, -tmax, tmax)
        V = field.sample(k, R, T)
        self.inside = geo.contains(R, T) & np.isfinite(V)
        self.clock = point_clock(R, T)
        lim = lim or style.symmetric_limit(V[self.inside], 0.998)
        self.lim = lim
        if k == "norm":
            self.rgb = colourise_magnitude(V, lim, decades=decades or 3.0)
        else:
            self.rgb = colourise(V, lim, decades=decades, gamma=gamma)
        surface = style.surface_rgb()
        ghost_col = np.array(style.mix(style.SURFACE, style.PANEL, 0.9))
        domain = geo.contains(R, T)
        self.ghost = np.where(domain[..., None], ghost_col, surface)

        self.im = ax.imshow(
            style.to_uint8(self.ghost),
            extent=extent,
            origin="upper",
            interpolation="bilinear",
            zorder=1,
        )
        ax.set_aspect("equal")
        ax.set_xlim(extent[0] - 0.05 * tmax, extent[1] + 0.05 * tmax)
        pad = 0.08 * span_r
        if self.horizontal:
            ax.set_ylim(r_min - pad, 1.0 + 2.5 * pad)
        else:
            ax.set_xlim(r_min - 2.5 * pad, 1.0 + 2.5 * pad)
            ax.set_ylim(-tmax * 1.03, tmax * 1.03)
        _hide_axes(ax)

        outline = geo.outline()
        poly = Polygon(self._xy(outline[0], outline[1]).T, closed=True, transform=ax.transData)
        if null_grid:
            self._draw_null_grid(poly)
        self._draw_geometry(labels)
        x, y = self._xy(*field.slice_curve(field.tau_start))
        self.front = style.GlowLine(ax, x, y, CREAM, lw=1.6, layers=7, alpha=0.06, zorder=6)

    def _xy(self, r, t):
        r, t = np.asarray(r), np.asarray(t)
        return np.array([t, r]) if self.horizontal else np.array([r, t])

    def _draw_null_grid(self, clip):
        """Faint light rays at 45 degrees, clipped to the domain."""
        tmax = self.geo.t_max
        step = 0.5
        r = np.array([self.field.r_min - 1, 2.0])
        for c in np.arange(-2 * tmax, 2 * tmax + step, step):
            for sgn in (1, -1):
                t = c + sgn * r
                (ln,) = self.ax.plot(
                    *self._xy(r, t), color=style.TEXT_DIM, lw=0.45, alpha=0.10, zorder=3
                )
                ln.set_clip_path(clip)

    def _draw_geometry(self, labels):
        ax, geo, r_min = self.ax, self.geo, self.field.r_min
        tmax = geo.t_max
        r = np.linspace(r_min, 1.0, 50)
        lines = [
            (r, geo.scri_plus(r)),
            (r, geo.scri_minus(r)),
            (np.array([1.0, 1.0]), np.array([-1.0, 1.0])),
        ]
        for rr, tt in lines:
            style.GlowLine(
                ax, *self._xy(rr, tt), style.GEOMETRY, lw=1.1, layers=4, alpha=0.05, zorder=5
            )
        ax.plot(
            *self._xy([r_min, r_min], [-tmax, tmax]),
            color=style.TEXT_DIM,
            lw=0.9,
            ls=(0, (2, 3)),
            zorder=5,
        )
        for tc in (-1.0, 1.0):
            x, y = self._xy(1.0, tc)
            ax.scatter([x], [y], s=60, color=CREAM, alpha=0.25, zorder=7, linewidths=0)
            ax.scatter([x], [y], s=14, color=CREAM, zorder=7, linewidths=0)
        if not labels:
            return
        span = 1.0 - r_min
        kw = dict(color=style.TEXT, fontsize=17, zorder=8, ha="center", va="center")
        rm = r_min + 0.42 * span
        off = 0.07 * span
        if self.horizontal:
            ax.text(geo.scri_plus(rm) + off, rm + off, r"$\mathscr{I}^{+}$", **kw)
            ax.text(geo.scri_minus(rm) - off, rm + off, r"$\mathscr{I}^{-}$", **kw)
            ax.text(
                0.0,
                1.0 + 0.11 * span,
                "cylinder at spatial infinity",
                color=style.TEXT_DIM,
                fontsize=11,
                ha="center",
                va="center",
                zorder=8,
            )
            ax.text(
                0.0,
                r_min - 0.045 * span,
                r"inner boundary  $\hat r = %g$" % (1 - r_min),
                color=style.TEXT_DIM,
                fontsize=10,
                ha="center",
                va="top",
                zorder=8,
            )
            # Beside the corners rather than above them, which keeps them
            # clear of the cylinder's caption when the cylinder is short.
            for tc, name, ha in ((-1.0, "-", "right"), (1.0, "+", "left")):
                ax.text(
                    tc + (0.035 if tc > 0 else -0.035) * span,
                    1.0 + 0.015 * span,
                    r"$I^{%s}$" % name,
                    color=style.TEXT_DIM,
                    fontsize=12,
                    ha=ha,
                    va="bottom",
                    zorder=8,
                )
        else:
            ax.text(rm + off, geo.scri_plus(rm) + off, r"$\mathscr{I}^{+}$", **kw)
            ax.text(rm + off, geo.scri_minus(rm) - off, r"$\mathscr{I}^{-}$", **kw)
            ax.text(
                1.0 + 0.09 * span,
                0.0,
                "cylinder",
                rotation=90,
                color=style.TEXT_DIM,
                fontsize=11,
                ha="center",
                va="center",
                zorder=8,
            )

    def update(self, tau):
        mask = self.inside & (self.clock <= tau + 1e-12)
        img = np.where(mask[..., None], self.rgb, self.ghost)
        if self.bloom:
            img = downsampled_bloom(img, factor=2, threshold=0.3)
        self.im.set_data(style.to_uint8(img))
        r, t = self.field.slice_curve(tau)
        self.front.set_data(*self._xy(r, t))


class DiscPanel:
    """psi_k on the current slice, on a meridional plane through the axis.

    The radius is the compactified radial coordinate: the outer circle is
    the cylinder at spatial infinity (until t = 1; after that, I+ cuts into
    the slice and the outer edge is I+), the inner circle the inner boundary.
    The angular pattern is the spin-weighted harmonic of psi_k.
    """

    def __init__(
        self,
        ax,
        field: SpacetimeField,
        k,
        size_px=360,
        inner=0.2,
        gamma=0.6,
        lim=None,
        label=True,
        bloom=True,
        decades=2.0,
    ):
        self.ax, self.field, self.k, self.inner, self.bloom = ax, field, k, inner, bloom
        st = field.st
        x = np.linspace(-1, 1, size_px)
        X, Z = np.meshgrid(x, x[::-1])
        D = np.hypot(X, Z)
        theta = np.arctan2(np.abs(X), Z)
        self.mask = (D <= 1.0) & (D >= inner)
        self.rr = radius_to_r(D[self.mask], field.r_min, inner, 1.0)
        Y = swsh(spin_weight(k), st.l, theta)
        self.Y = (Y / np.abs(Y).max())[self.mask]
        self.lim = lim or field.limit(k)
        self.gamma = gamma
        self.decades = decades
        self.surface = np.broadcast_to(style.surface_rgb(), (size_px, size_px, 3)).copy()
        self.im = ax.imshow(
            style.to_uint8(self.surface), extent=(-1, 1, -1, 1), interpolation="bilinear"
        )
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.set_aspect("equal")
        _hide_axes(ax)
        self.outer = Circle((0, 0), 1.0, fill=False, ec=style.GEOMETRY, lw=0.9, alpha=0.7)
        ax.add_patch(self.outer)
        ax.add_patch(Circle((0, 0), inner, fill=False, ec=style.TEXT_DIM, lw=0.7, ls=(0, (2, 2))))
        ax.plot([0, 0], [-1.08, 1.08], color=style.TEXT_DIM, lw=0.5, alpha=0.35)
        if label:
            ax.text(
                0.0, -1.2, r"$\psi_{%d}$" % k, color=style.TEXT, fontsize=17, ha="center", va="top"
            )
            ax.text(
                0.0,
                -1.47,
                "spin weight %+d" % spin_weight(k),
                color=style.TEXT_DIM,
                fontsize=9.5,
                ha="center",
                va="top",
            )

    def update(self, tau):
        prof = self.field.profile(tau, self.k, self.rr)
        vals = prof * self.Y
        img = self.surface.copy()
        ok = np.isfinite(vals)
        sub = np.broadcast_to(style.surface_rgb(), (ok.size, 3)).copy()
        sub[ok] = colourise(vals[ok], self.lim, decades=self.decades, gamma=self.gamma)
        img[self.mask] = sub
        if self.bloom:
            img = style.bloom(
                img, sigmas=(2.0, 7.0, 18.0), strengths=(0.3, 0.25, 0.2), threshold=0.3
            )
        self.im.set_data(style.to_uint8(img))
        _, r_top = self.field.r_range(tau)
        self.outer.set_radius(display_radius(r_top, self.field.r_min, self.inner, 1.0))
        self.outer.set_edgecolor(style.GEOMETRY if tau <= 1 else CREAM)


class ScriTrace:
    """A field on I+ against time, drawn up to the current time."""

    def __init__(self, ax, field: SpacetimeField, k=4, color=None, title=True):
        st = field.st
        self.ax, self.field, self.k = ax, field, k
        self.t = np.asarray(st.scri_t)
        self.y = np.asarray(st.scri)[:, k]
        lim = 1.15 * np.abs(self.y).max() or 1.0
        ax.set_xlim(self.t[0], self.t[-1])
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color=style.RULE, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(style.RULE)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=9, colors=style.TEXT_DIM)
        ax.set_xlabel(r"$t$ on $\mathscr{I}^{+}$", fontsize=10, color=style.TEXT_DIM)
        color = color or style.SERIES[k]
        self.line = style.GlowLine(ax, self.t[:1], self.y[:1], color, lw=1.8, layers=6)
        (self.dot,) = ax.plot([], [], "o", ms=5, color=style.mix(color, "#ffffff", 0.5))
        if title:
            ax.set_title(
                r"$\psi_{%d}$ arriving at $\mathscr{I}^{+}$" % k,
                fontsize=12,
                color=style.TEXT,
                loc="left",
                pad=8,
            )

    def update(self, tau):
        n = int(np.searchsorted(self.t, tau, side="right"))
        if n < 1:
            self.line.set_data([], [])
            self.dot.set_data([], [])
            return
        self.line.set_data(self.t[:n], self.y[:n])
        self.dot.set_data(self.t[n - 1 : n], self.y[n - 1 : n])
