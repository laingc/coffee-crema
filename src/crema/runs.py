"""Scenes for ordinary COFFEE output: fields on a fixed 1D or 2D grid.

* :class:`LinesScene` (1D): the run as a space-time picture that fills in as
  time passes, with the current profile of every variable beside it.
* :class:`FieldScene` (2D): one variable as a glowing map, with the norm of
  every variable against time.

Both read a :class:`crema.io.Run`, as :func:`crema.io.load_coffee` returns
it, and use the same timeline and :func:`crema.scenes.render` as the
spin-2 scenes.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from . import style
from .io import Run
from .panels import colourise, downsampled_bloom
from .scenes import _figure


def _labels(run: Run, labels=None):
    if labels:
        labels = list(labels)
        if len(labels) != run.nvar:
            raise ValueError("%d labels for %d variables" % (len(labels), run.nvar))
        return labels
    return ["u%d" % i for i in range(run.nvar)] if run.nvar > 1 else ["u"]


def _math(label):
    """Wraps a label in mathtext unless it already is or is plain text."""
    if "$" in label or " " in label:
        return label
    if "_" in label or "\\" in label:
        return "$%s$" % label
    return "$%s$" % label if len(label) <= 3 else label


class _Clock:
    """Linear interpolation of a run's data in time."""

    def __init__(self, run: Run):
        self.run = run
        self.t = np.asarray(run.times, dtype=float)

    def at(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        j = int(np.clip(np.searchsorted(self.t, t, side="right"), 1, len(self.t) - 1))
        t0, t1 = self.t[j - 1], self.t[j]
        w = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return (1 - w) * self.run.data[j - 1] + w * self.run.data[j]


def _header(fig, title, subtitle, x=0.035):
    texts = [
        fig.text(x, 0.935, title, fontsize=26, weight="semibold", color=style.TEXT, va="center"),
        fig.text(
            x, 0.893, subtitle, fontsize=13, weight="light", color=style.TEXT_DIM, va="center"
        ),
    ]
    clock = fig.text(
        0.965, 0.935, "", fontsize=20, family=style.MONO, color=style.TEXT, ha="right", va="center"
    )
    return texts, clock


def _footer(fig, run: Run, extra=""):
    shape = " x ".join(str(len(a)) for a in run.axes)
    left = "COFFEE output  ·  %s  ·  %s grid  ·  %d steps stored" % (
        run.name,
        shape,
        len(run.times),
    )
    fig.text(0.035, 0.016, left + extra, fontsize=9, color=style.TEXT_DIM, va="bottom")
    fig.text(
        0.965,
        0.016,
        "coffee-crema",
        fontsize=9,
        color=style.TEXT_DIM,
        ha="right",
        va="bottom",
        family=style.MONO,
    )


def _plain_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(style.RULE)
    ax.tick_params(labelsize=9, colors=style.TEXT_DIM)


class LinesScene:
    """A 1D run: the space-time picture of one variable filling in, and the
    current profile of every variable."""

    def __init__(
        self,
        run: Run,
        var=0,
        labels=None,
        title=None,
        subtitle=None,
        width=1920,
        height=1080,
        decades=2.0,
    ):
        if run.dim != 1:
            raise ValueError("LinesScene needs a 1D run, not %dD" % run.dim)
        self.run, self.clock_ = run, _Clock(run)
        self.labels = _labels(run, labels)
        fig = self.fig = _figure(width, height)
        x, t = np.asarray(run.axes[0], dtype=float), self.clock_.t
        self.x = x
        title = title or "COFFEE evolution"
        subtitle = (
            subtitle
            or "%s against x and t, and every variable on the current slice" % (self.labels[var])
        )
        self.texts, self.clock = _header(fig, title, subtitle)
        _footer(fig, run)

        # Space-time picture: x across, t up. Resample to a regular t grid.
        ax = self.ax = fig.add_axes((0.06, 0.09, 0.47, 0.74))
        nt = int(min(900, max(200, len(t))))
        tt = np.linspace(t[0], t[-1], nt)
        rows = np.stack([self.clock_.at(s)[var] for s in tt])
        self.lim = style.symmetric_limit(rows, 0.999)
        rgb = colourise(rows, self.lim, decades=decades)
        self.rgb = downsampled_bloom(rgb, factor=1, sigmas=(1.5, 5.0, 14.0))
        self.tt = tt
        self.blank = np.broadcast_to(style.surface_rgb(), self.rgb.shape).copy()
        ghost = 0.88 * self.blank + 0.12 * self.rgb
        self.ghost = ghost
        extent = (x[0], x[-1], t[0], t[-1])
        self.image = ax.imshow(
            style.to_uint8(ghost),
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="bilinear",
        )
        _plain_axes(ax)
        ax.set_xlabel("x", fontsize=11, color=style.TEXT_DIM)
        ax.set_ylabel("t", fontsize=11, color=style.TEXT_DIM, rotation=0, labelpad=10)
        self.front = style.GlowLine(
            ax, [x[0], x[-1]], [t[0], t[0]], style.GEOMETRY, lw=1.2, layers=5
        )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(t[0], t[-1])

        # Current profiles.
        pax = self.pax = fig.add_axes((0.60, 0.20, 0.365, 0.52))
        lim = 1.12 * float(np.nanmax(np.abs(run.data))) or 1.0
        pax.set_xlim(x[0], x[-1])
        pax.set_ylim(-lim if np.nanmin(run.data) < 0 else -0.05 * lim, lim)
        pax.axhline(0, color=style.RULE, lw=0.8)
        _plain_axes(pax)
        pax.set_xlabel("x", fontsize=11, color=style.TEXT_DIM)
        self.lines = []
        for i in range(run.nvar):
            c = style.SERIES[i % len(style.SERIES)]
            self.lines.append(style.GlowLine(pax, x, run.data[0, i], c, lw=1.8, layers=6))
        if run.nvar > 1:
            handles = [line.core for line in self.lines]
            pax.legend(
                handles,
                [_math(s) for s in self.labels],
                loc="upper right",
                frameon=False,
                fontsize=11,
                labelcolor=style.TEXT,
            )
        pax.set_title("On the current slice", fontsize=12, color=style.TEXT, loc="left", pad=10)

    def update(self, s):
        t = s.tau
        for txt in self.texts:
            txt.set_alpha(s.fade)
        self.clock.set_text("t = %.3f" % t)
        n = int(np.searchsorted(self.tt, t, side="right"))
        img = self.ghost.copy()
        img[:n] = self.rgb[:n]
        self.image.set_data(style.to_uint8(img))
        self.front.set_data([self.x[0], self.x[-1]], [t, t])
        u = self.clock_.at(t)
        for i, line in enumerate(self.lines):
            line.set_data(self.x, u[i])

    @property
    def tau_range(self):
        return float(self.clock_.t[0]), float(self.clock_.t[-1])


class FieldScene:
    """A 2D run: one variable as a glowing map, the norms of all of them
    against time beside it."""

    def __init__(
        self,
        run: Run,
        var=0,
        labels=None,
        title=None,
        subtitle=None,
        width=1920,
        height=1080,
        decades=None,
        gamma=0.7,
        size_px=None,
    ):
        if run.dim != 2:
            raise ValueError("FieldScene needs a 2D run, not %dD" % run.dim)
        self.run, self.clock_, self.var = run, _Clock(run), var
        self.labels = _labels(run, labels)
        fig = self.fig = _figure(width, height)
        title = title or "COFFEE evolution"
        subtitle = subtitle or "%s on a %s grid" % (
            _math(self.labels[var]),
            " x ".join(str(len(a)) for a in run.axes),
        )
        self.texts, self.clock = _header(fig, title, subtitle)
        _footer(fig, run)

        x, y = (np.asarray(a, dtype=float) for a in run.axes)
        aspect = (y[-1] - y[0]) / (x[-1] - x[0])
        h = 0.76
        w = min(0.56, h * height / width / aspect)
        ax = self.ax = fig.add_axes((0.035, 0.07, w, h))
        ax.set_axis_off()
        self.extent = (x[0], x[-1], y[0], y[-1])
        self.size_px = size_px or int(h * height)
        # The typical peak, not the largest: initial data are often much
        # stronger than what follows, and would leave later frames dim.
        peaks = np.abs(run.data[:, var]).reshape(len(run.times), -1).max(axis=1)
        self.lim = float(np.median(peaks)) or 1.0
        self.decades, self.gamma = decades, gamma
        self.image = ax.imshow(
            self._rgb(run.data[0, var]),
            origin="lower",
            extent=self.extent,
            interpolation="bilinear",
        )
        ax.add_patch(
            Rectangle(
                (x[0], y[0]),
                x[-1] - x[0],
                y[-1] - y[0],
                fill=False,
                ec=style.GEOMETRY,
                lw=1.0,
                alpha=0.6,
            )
        )

        # Norms against time.
        tax = self.tax = fig.add_axes((0.56, 0.16, 0.405, 0.56))
        dA = np.prod([abs(a[1] - a[0]) for a in run.axes])
        norms = np.sqrt(np.sum(run.data.astype(float) ** 2, axis=(2, 3)) * dA)  # (nt, nvar)
        self.t = np.asarray(run.times, dtype=float)
        self.norms = norms
        tax.set_xlim(self.t[0], self.t[-1])
        tax.set_ylim(0, 1.15 * float(norms.max()) or 1.0)
        _plain_axes(tax)
        tax.set_xlabel("t", fontsize=11, color=style.TEXT_DIM)
        tax.set_title(
            r"$L^2$ norm of each variable", fontsize=12, color=style.TEXT, loc="left", pad=10
        )
        self.traces = []
        for i in range(run.nvar):
            c = style.SERIES[i % len(style.SERIES)]
            self.traces.append(style.GlowLine(tax, self.t[:1], norms[:1, i], c, lw=1.8, layers=5))
        if run.nvar > 1:
            tax.legend(
                [tr.core for tr in self.traces],
                [_math(s) for s in self.labels],
                loc="upper right",
                frameon=False,
                fontsize=11,
                labelcolor=style.TEXT,
            )

    def _rgb(self, values):
        from scipy.ndimage import zoom

        v = np.asarray(values, dtype=float).T  # imshow rows are y
        f = self.size_px / max(v.shape)
        if f > 1.05:
            v = zoom(v, f, order=3)
        rgb = colourise(v, self.lim, decades=self.decades, gamma=self.gamma)
        return style.to_uint8(downsampled_bloom(rgb, factor=2))

    def update(self, s):
        t = s.tau
        for txt in self.texts:
            txt.set_alpha(s.fade)
        self.clock.set_text("t = %.3f" % t)
        self.image.set_data(self._rgb(self.clock_.at(t)[self.var]))
        n = max(1, int(np.searchsorted(self.t, t, side="right")))
        for i, tr in enumerate(self.traces):
            tr.set_data(self.t[:n], self.norms[:n, i])

    @property
    def tau_range(self):
        return float(self.clock_.t[0]), float(self.clock_.t[-1])


def scene_for(run: Run, **kw):
    """The scene that suits the run's dimension."""
    if run.dim == 1:
        return LinesScene(run, **kw)
    if run.dim == 2:
        return FieldScene(run, **kw)
    raise ValueError("no scene for %dD runs yet" % run.dim)


__all__ = ["FieldScene", "LinesScene", "scene_for"]
