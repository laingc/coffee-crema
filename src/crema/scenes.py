"""Scenes: whole frames built from panels, and their timelines.

A scene is a figure plus an ``update(frame_state)``; :func:`render` runs a
timeline of states through it into a video, a poster frame or both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import style
from .field import SpacetimeField
from .io import Spacetime
from .panels import CREAM, DiagramPanel, DiscPanel, ScaleKey, ScriTrace


@dataclass
class State:
    tau: float
    fade: float = 1.0  # opacity of titles (for the intro)


def timeline(tau0, tau1, fps=30, seconds=14.0, intro=1.2, outro=2.5, ease=True):
    """Frame states: a hold on the first slice, the evolution, a final hold."""
    n_in, n_out = int(round(intro * fps)), int(round(outro * fps))
    n = max(int(round(seconds * fps)), 2)
    u = np.linspace(0, 1, n)
    if ease:
        # Slower at both ends: speed 1 - a cos(2 pi u), monotone for a < 1.
        a = 0.35
        u = u - a * np.sin(2 * np.pi * u) / (2 * np.pi)
    taus = tau0 + (tau1 - tau0) * u
    states = [State(tau0, fade=min(1.0, (i + 1) / max(n_in, 1))) for i in range(n_in)]
    states += [State(float(t)) for t in taus]
    states += [State(tau1) for _ in range(n_out)]
    return states


def _figure(width=1920, height=1080, dpi=100):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply()
    return plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)


def clock_label(field, tau):
    phase = field.phase_at(tau)
    gauge = "horizontal gauge" if phase == 0 else "diagonal gauge"
    return "t = %+.3f" % tau, gauge


class HeroScene:
    """The diagram across the top, five field discs and the signal on I+ below."""

    def __init__(self, st: Spacetime, k="norm", width=1920, height=1080, title=None, subtitle=None):
        self.st, self.field = st, SpacetimeField(st)
        fig = self.fig = _figure(width, height)
        a = st.attrs
        title = title or a.get("title", "COFFEE evolution")
        subtitle = subtitle or (
            "Linearised spin-2 field, l = %d, from past null infinity through the cylinder "
            "at spatial infinity to future null infinity" % st.l
        )
        self.texts = [
            fig.text(
                0.035, 0.935, title, fontsize=26, weight="semibold", color=style.TEXT, va="center"
            ),
            fig.text(
                0.035,
                0.893,
                subtitle,
                fontsize=13,
                weight="light",
                color=style.TEXT_DIM,
                va="center",
            ),
        ]
        self.clock = fig.text(
            0.965,
            0.935,
            "",
            fontsize=20,
            family=style.MONO,
            color=style.TEXT,
            ha="right",
            va="center",
        )
        self.gauge = fig.text(
            0.965, 0.895, "", fontsize=11, color=style.TEXT_DIM, ha="right", va="center"
        )
        credit = "COFFEE %s  ·  %s  ·  N = %s" % (
            a.get("coffee", ""),
            a.get("paper", "arXiv:2608.01541"),
            a.get("N", "?"),
        )
        fig.text(0.035, 0.016, credit, fontsize=9, color=style.TEXT_DIM, va="bottom")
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

        ax = fig.add_axes((0.02, 0.385, 0.96, 0.49))
        self.diagram = DiagramPanel(ax, self.field, k=k, width_px=int(0.96 * width))
        if k == "norm":
            fig.text(
                0.035, 0.80, r"Field strength $|\psi|$", fontsize=13, color=style.TEXT, va="bottom"
            )
            fig.text(
                0.035,
                0.775,
                "all five components, over the whole spacetime",
                fontsize=10,
                color=style.TEXT_DIM,
                va="bottom",
            )
            kax = fig.add_axes((0.035, 0.735, 0.13, 0.012))
            ScaleKey(kax, self.diagram.lim, decades=3.0)
        else:
            fig.text(0.035, 0.80, r"$\psi_{%d}$" % k, fontsize=13, color=style.TEXT, va="bottom")

        self.discs = []
        size = 0.225
        w = size * height / width
        x0, gap = 0.035, 0.008
        for i in range(5):
            dax = fig.add_axes((x0 + i * (w + gap), 0.095, w, size))
            self.discs.append(DiscPanel(dax, self.field, i, size_px=int(size * height)))
        fig.text(
            x0,
            0.345,
            "The five components on the current slice, in a plane through the axis of symmetry",
            fontsize=11,
            color=style.TEXT_DIM,
            va="bottom",
        )
        tax = fig.add_axes((0.755, 0.135, 0.21, 0.17))
        self.trace = ScriTrace(tax, self.field, k=4)

    def update(self, s: State):
        for t in self.texts:
            t.set_alpha(s.fade)
        c, g = clock_label(self.field, s.tau)
        self.clock.set_text(c)
        self.gauge.set_text(g)
        self.diagram.update(s.tau)
        for d in self.discs:
            d.update(s.tau)
        self.trace.update(s.tau)

    @property
    def tau_range(self):
        return self.field.tau_start, self.field.tau_end


class DiagramScene:
    """One component over the conformal diagram, upright, with its disc."""

    def __init__(self, st: Spacetime, k=4, width=1920, height=1080, title=None):
        self.st, self.field = st, SpacetimeField(st)
        fig = self.fig = _figure(width, height)
        a = st.attrs
        self.texts = [
            fig.text(
                0.05,
                0.9,
                title or a.get("title", ""),
                fontsize=26,
                weight="semibold",
                color=style.TEXT,
            ),
            fig.text(
                0.05,
                0.86,
                r"$\psi_{%d}$, linearised spin-2 field, l = %d" % (k, st.l),
                fontsize=14,
                weight="light",
                color=style.TEXT_DIM,
            ),
        ]
        self.clock = fig.text(0.05, 0.78, "", fontsize=22, family=style.MONO, color=style.TEXT)
        self.gauge = fig.text(0.05, 0.745, "", fontsize=12, color=style.TEXT_DIM)
        ax = fig.add_axes((0.36, 0.03, 0.34, 0.94))
        self.diagram = DiagramPanel(
            ax, self.field, k=k, orientation="vertical", width_px=int(0.94 * height)
        )
        dax = fig.add_axes((0.72, 0.30, 0.26, 0.26 * width / height * 0.95))
        self.disc = DiscPanel(dax, self.field, k, size_px=int(0.26 * width))
        fig.text(
            0.05,
            0.06,
            "COFFEE %s  ·  %s" % (a.get("coffee", ""), a.get("paper", "")),
            fontsize=9,
            color=style.TEXT_DIM,
        )

    def update(self, s: State):
        for t in self.texts:
            t.set_alpha(s.fade)
        c, g = clock_label(self.field, s.tau)
        self.clock.set_text(c)
        self.gauge.set_text(g)
        self.diagram.update(s.tau)
        self.disc.update(s.tau)

    @property
    def tau_range(self):
        return self.field.tau_start, self.field.tau_end


SCENES = {"hero": HeroScene, "diagram": DiagramScene}


def render(scene, out=None, poster=None, poster_tau=None, fps=30, seconds=14.0, progress=True):
    """Runs a scene's timeline into a video (out) and/or a poster frame."""
    from .movie import Movie
    from .movie import poster as save_poster

    tau0, tau1 = scene.tau_range
    if out:
        states = timeline(tau0, tau1, fps=fps, seconds=seconds)
        with Movie(out, scene.fig, fps=fps) as movie:
            last = None
            for i, s in enumerate(states):
                if last is not None and s == last:
                    movie.frame()  # unchanged: skip the update
                else:
                    scene.update(s)
                    movie.frame()
                last = s
                if progress and (i % 30 == 0 or i == len(states) - 1):
                    print("\r  frame %d/%d" % (i + 1, len(states)), end="", flush=True)
        if progress:
            print()
    if poster:
        tau = poster_tau if poster_tau is not None else tau0 + 0.62 * (tau1 - tau0)
        scene.update(State(tau))
        save_poster(scene.fig, poster)
    return out


__all__ = ["CREAM", "SCENES", "HeroScene", "DiagramScene", "State", "render", "timeline"]
