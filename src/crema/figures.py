"""Still figures from spacetime files."""

from __future__ import annotations

import numpy as np

from . import style
from .field import SpacetimeField
from .io import Spacetime
from .panels import DiagramPanel
from .physics import spin_weight
from .scenes import _figure


def components(st: Spacetime, width=2400, height=1500, decades=2.0):
    """The five components over the whole spacetime, and what reaches I+.

    Each diagram has its own colour scale (the components differ by orders
    of magnitude), with an asinh stretch over ``decades`` decades so that
    weak features stay visible. The last panel shows each component on I+
    scaled to its own peak, which is printed beside it.
    """
    field = SpacetimeField(st)
    fig = _figure(width, height)
    a = st.attrs
    fig.text(
        0.03,
        0.955,
        a.get("title", "COFFEE evolution"),
        fontsize=30,
        weight="semibold",
        color=style.TEXT,
        va="center",
    )
    fig.text(
        0.03,
        0.915,
        "The five components of the linearised spin-2 field, l = %d, over the "
        "whole conformal spacetime (signed, each on its own scale)" % st.l,
        fontsize=15,
        weight="light",
        color=style.TEXT_DIM,
        va="center",
    )
    fig.text(
        0.03,
        0.015,
        "COFFEE %s  ·  %s  ·  N = %s" % (a.get("coffee", ""), a.get("paper", ""), a.get("N", "?")),
        fontsize=10,
        color=style.TEXT_DIM,
    )
    fig.text(
        0.97,
        0.015,
        "coffee-crema",
        fontsize=10,
        color=style.TEXT_DIM,
        ha="right",
        family=style.MONO,
    )

    cells = [
        (0.03 + c * 0.485, 0.06 + (2 - r) * 0.285, 0.455, 0.255) for r in range(3) for c in range(2)
    ]
    for k in range(5):
        ax = fig.add_axes(cells[k])
        panel = DiagramPanel(
            ax, field, k=k, width_px=int(cells[k][2] * width), labels=False, decades=decades
        )
        panel.update(field.tau_end)
        panel.front.set_visible(False)
        ax.text(
            0.0,
            1.0,
            r"$\psi_{%d}$" % k,
            transform=ax.transAxes,
            fontsize=20,
            color=style.TEXT,
            va="top",
        )
        ax.text(
            0.0,
            0.86,
            "spin weight %+d" % spin_weight(k),
            transform=ax.transAxes,
            fontsize=11,
            color=style.TEXT_DIM,
            va="top",
        )

    ax = fig.add_axes(
        (cells[5][0] + 0.03, cells[5][1] + 0.03, cells[5][2] - 0.05, cells[5][3] - 0.05)
    )
    t = np.asarray(st.scri_t)
    y = np.asarray(st.scri)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(style.RULE)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, colors=style.TEXT_DIM)
    ax.set_xlabel(r"$t$ on $\mathscr{I}^{+}$", fontsize=12, color=style.TEXT_DIM)
    ax.set_title(
        r"What reaches $\mathscr{I}^{+}$, each scaled to its peak",
        fontsize=14,
        color=style.TEXT,
        loc="left",
        pad=10,
    )
    for k in range(5):
        peak = float(np.abs(y[:, k]).max()) or 1.0
        off = 4 - k
        ax.axhline(off, color=style.RULE, lw=0.6)
        c = style.SERIES[k]
        style.GlowLine(ax, t, off + 0.42 * y[:, k] / peak, c, lw=1.6, layers=5)
        ax.text(
            t[0] - 0.02 * (t[-1] - t[0]),
            off,
            r"$\psi_{%d}$" % k,
            color=style.TEXT,
            fontsize=13,
            ha="right",
            va="center",
        )
        ax.text(
            t[-1],
            off + 0.3,
            "peak %.2g" % peak,
            color=style.TEXT_DIM,
            fontsize=9,
            ha="right",
            va="bottom",
        )
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.6, 4.6)
    return fig


FIGURES = {"components": components}

__all__ = ["FIGURES", "components"]
