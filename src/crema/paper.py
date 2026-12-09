"""Publication plots: crema typography and colours on a white background.

The caller supplies the data, scales, labels and scientific notation. This
module handles presentation and vector export; it never rescales the data.
"""

from __future__ import annotations

from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import style

# The component order matches the screen palette, with darker inks for paper.
SERIES = ("#1a66b3", "#b95016", "#007e66", "#8c6500", "#a6306b", "#6c4da3")
TEXT = "#20232a"
TEXT_DIM = "#555b65"
RULE = "#dfe2e6"

# Colour maps for 2D plots on white paper (Matplotlib names, registered by the theme).
# Both are built in OKLCH with lightness monotone in |value - reference|.
SEQUENTIAL = "crema_r"  # magnitudes: cream (small) to roast (large)
DIVERGING = "latte"  # signed values about a reference: blue below, amber above, light middle


def _params(font_size=8):
    from cycler import cycler

    style._add_fonts()
    style.register_cmaps()
    return {
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "axes.facecolor": "white",
        "axes.edgecolor": TEXT_DIM,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "image.cmap": SEQUENTIAL,
        "grid.color": RULE,
        "grid.alpha": 1.0,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "text.color": TEXT,
        "text.usetex": False,
        "font.family": style.FONT,
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.titleweight": "medium",
        "axes.labelsize": font_size,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
        "legend.fontsize": font_size - 1,
        "mathtext.fontset": "stixsans",
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def apply(*, font_size=8):
    """Set publication defaults for a standalone plotting script."""
    import matplotlib as mpl

    mpl.rcParams.update(_params(font_size))


@contextmanager
def theme(*, font_size=8):
    """Use publication defaults in a block, then restore the previous theme."""
    import matplotlib as mpl

    with mpl.rc_context(_params(font_size)):
        yield


def subplots(*args, **kwargs):
    """Create Matplotlib axes with publication defaults and fitted labels.

    Accepts the arguments of ``matplotlib.pyplot.subplots``. Pass
    ``layout=None`` when the caller arranges the panels and legends itself.
    Defaults remain active so that subsequent lines and labels match.
    """
    from matplotlib import pyplot as plt

    apply()
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(*args, **kwargs)


def save(fig, path, **kwargs):
    """Export a PDF, SVG or PNG, recording coffee-crema as its renderer.

    PDF fonts are embedded as TrueType; SVG text stays editable. Curves
    remain vectors in PDF and SVG. Explicit savefig options take precedence.
    """
    import matplotlib as mpl

    path = Path(path)
    suffix = str(kwargs.get("format", path.suffix.lstrip("."))).lower()
    if suffix not in ("pdf", "svg", "png"):
        raise ValueError("Publication figures need a .pdf, .svg or .png output")
    try:
        renderer = f"coffee-crema {version('coffee-crema')}"
    except PackageNotFoundError:
        renderer = "coffee-crema (source checkout)"
    key = "Software" if suffix == "png" else "Creator"
    metadata = {key: renderer, **kwargs.pop("metadata", {})}
    kwargs.setdefault("facecolor", "white")
    kwargs.setdefault("transparent", False)
    kwargs.setdefault("bbox_inches", "tight")
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig.savefig(path, metadata=metadata, **kwargs)
    return path
