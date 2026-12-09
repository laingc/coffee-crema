"""The crema look: a dark theme, colour maps and glow effects.

Colours are built in OKLCH (perceptual lightness, chroma, hue) so that
lightness rises monotonically along every colour map, then converted to sRGB
and pulled back into the sRGB gamut by lowering chroma only.

Roles:

* ``SERIES``: one colour per field component, in a fixed order (psi_0 first).
  The five dark-mode steps of a validated categorical palette; adjacent pairs
  stay distinguishable under the common colour-vision deficiencies.
* ``espresso``: diverging map for signed fields. Blue below zero, amber above,
  a dark neutral grey at zero, so that a field at rest is dark and waves glow.
* ``crema``: sequential map for magnitudes, from roast-dark to cream.
* ``latte``: diverging map for print. The same blue and amber as espresso, but
  with a light neutral middle, so that the reference value is quiet on white
  paper. On paper, use ``crema_r`` (cream to roast) for magnitudes.
"""

from __future__ import annotations

from importlib import resources

import numpy as np

# Surfaces and inks (dark mode).
SURFACE = "#0d0f14"  # figure background
PANEL = "#12151c"  # raised panels, insets
RULE = "#262b35"  # axes, grid lines
TEXT = "#e9e7e3"  # primary text
TEXT_DIM = "#9b9ea6"  # secondary text, reference lines
GEOMETRY = "#c9ccd4"  # the conformal boundaries: I+, I-, the cylinder

# Categorical slots, in fixed order: psi_0 ... psi_4.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]

# ---------------------------------------------------------------------------
# OKLCH -> sRGB


def _oklab_to_linear_srgb(L, a, b):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_**3, m_**3, s_**3
    r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, bb], axis=-1)


def _encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _in_gamut(rgb, eps=1e-6):
    return np.all((rgb >= -eps) & (rgb <= 1 + eps), axis=-1)


def oklch(L, C, h):
    """sRGB colours (..., 3) in [0, 1] for OKLCH arrays.

    Out-of-gamut colours keep their lightness and hue; their chroma is
    lowered (by bisection) until they fit.
    """
    L, C, h = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (L, C, h)))
    hr = np.deg2rad(h)
    lo, hi = np.zeros_like(C), C.copy()
    rgb = _oklab_to_linear_srgb(L, hi * np.cos(hr), hi * np.sin(hr))
    ok = _in_gamut(rgb)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        inside = _in_gamut(_oklab_to_linear_srgb(L, mid * np.cos(hr), mid * np.sin(hr)))
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    c = np.where(ok, C, lo)
    return _encode(_oklab_to_linear_srgb(L, c * np.cos(hr), c * np.sin(hr)))


def oklch_lightness(rgb):
    """OKLab lightness of sRGB colours in [0, 1] (for tests)."""
    rgb = np.asarray(rgb, dtype=float)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363329953 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    return 0.2104542553 * np.cbrt(l) + 0.7936177850 * np.cbrt(m) - 0.0040720468 * np.cbrt(s)


# ---------------------------------------------------------------------------
# Colour maps

N_COLOURS = 512
DIVERGING_MID_L = 0.205
DIVERGING_TOP_L = 0.94
COOL_HUE, WARM_HUE = 248.0, 58.0


def _arm(n, hue, top_hue=None):
    """One arm of the diverging map, from the neutral midpoint outwards."""
    u = np.linspace(0.0, 1.0, n)
    L = DIVERGING_MID_L + (DIVERGING_TOP_L - DIVERGING_MID_L) * u**0.9
    # Chroma rises from 0 at the midpoint and eases off towards white.
    C = 0.17 * np.clip(u / 0.55, 0, 1) ** 0.9 * (1 - 0.55 * np.clip((u - 0.7) / 0.3, 0, 1))
    h = np.full(n, hue) if top_hue is None else hue + (top_hue - hue) * u**2
    return oklch(L, C, h)


def espresso_colours(n=N_COLOURS):
    half = n // 2
    cool = _arm(half, COOL_HUE, 235.0)[::-1]
    warm = _arm(half, WARM_HUE, 75.0)
    return np.concatenate([cool, warm])


LATTE_MID_L = 0.97
LATTE_END_L = 0.38


def latte_colours(n=N_COLOURS):
    """Diverging map for white paper: lightness falls from the middle outwards."""
    u = np.linspace(0.0, 1.0, n // 2)
    L = LATTE_MID_L - (LATTE_MID_L - LATTE_END_L) * u**0.9
    # Chroma rises from 0 at the midpoint; a little hue drift deepens the ends.
    C = 0.16 * np.clip(u / 0.6, 0, 1) ** 0.9
    cool = oklch(L, C, COOL_HUE + 10.0 * u**2)[::-1]
    warm = oklch(L, C, WARM_HUE - 12.0 * u**2)
    return np.concatenate([cool, warm])


def crema_colours(n=N_COLOURS):
    u = np.linspace(0.0, 1.0, n)
    L = 0.185 + 0.78 * u**0.95
    C = 0.155 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.75) + 0.01
    h = 42.0 + 45.0 * u
    return oklch(L, C, h)


def _make_cmaps():
    from matplotlib.colors import ListedColormap

    esp = ListedColormap(espresso_colours(), name="espresso")
    cre = ListedColormap(crema_colours(), name="crema")
    lat = ListedColormap(latte_colours(), name="latte")
    maps = {"espresso": esp, "crema": cre, "latte": lat}
    return {**maps, **{f"{k}_r": m.reversed() for k, m in maps.items()}}


_CMAPS = None


def cmap(name):
    """The crema colour maps by name: espresso, latte (diverging) or crema, or their _r."""
    global _CMAPS
    if _CMAPS is None:
        _CMAPS = _make_cmaps()
    return _CMAPS[name]


def register_cmaps():
    import matplotlib

    for name in ("espresso", "espresso_r", "crema", "crema_r", "latte", "latte_r"):
        if name not in matplotlib.colormaps:
            matplotlib.colormaps.register(cmap(name), name=name)


# ---------------------------------------------------------------------------
# Typography and matplotlib defaults

FONT = "IBM Plex Sans"
MONO = "IBM Plex Mono"
_FONTS_ADDED = False


def _add_fonts():
    global _FONTS_ADDED
    if _FONTS_ADDED:
        return
    from matplotlib import font_manager

    for entry in resources.files("crema.fonts").iterdir():
        if entry.name.endswith(".ttf"):
            with resources.as_file(entry) as path:
                font_manager.fontManager.addfont(str(path))
    _FONTS_ADDED = True


def apply():
    """Sets matplotlib's defaults to the crema theme."""
    import matplotlib as mpl

    _add_fonts()
    register_cmaps()
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": RULE,
            "axes.labelcolor": TEXT_DIM,
            "axes.titlecolor": TEXT,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "grid.color": RULE,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
            "xtick.labelcolor": TEXT_DIM,
            "ytick.labelcolor": TEXT_DIM,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "text.color": TEXT,
            "font.family": FONT,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "medium",
            "axes.labelsize": 11,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_DIM,
            "mathtext.fontset": "stixsans",
            "lines.solid_capstyle": "round",
            "image.interpolation": "bilinear",
        }
    )


# ---------------------------------------------------------------------------
# Glow


class GlowLine:
    """A line drawn over wider, fainter copies of itself, so that it glows."""

    def __init__(self, ax, x, y, color, lw=2.0, layers=6, spread=1.7, alpha=0.07, **kw):
        self.halo = [
            ax.plot(
                x, y, color=color, lw=lw + spread * i, alpha=alpha, solid_capstyle="round", **kw
            )[0]
            for i in range(layers, 0, -1)
        ]
        (self.core,) = ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", **kw)
        # A thin bright centre makes the core read as a light source.
        (self.hot,) = ax.plot(
            x, y, color=mix(color, "#ffffff", 0.55), lw=max(lw * 0.35, 0.5), alpha=0.9, **kw
        )

    @property
    def artists(self):
        return [*self.halo, self.core, self.hot]

    def set_data(self, x, y):
        for a in self.artists:
            a.set_data(x, y)

    def set_visible(self, v):
        for a in self.artists:
            a.set_visible(v)


def to_rgb(color):
    from matplotlib.colors import to_rgb as _to_rgb

    return np.array(_to_rgb(color))


def mix(c1, c2, w):
    """Mixes two colours: w = 0 gives c1, w = 1 gives c2."""
    return tuple((1 - w) * to_rgb(c1) + w * to_rgb(c2))


def bloom(rgb, sigmas=(3.0, 12.0, 36.0), strengths=(0.35, 0.3, 0.25), threshold=0.35):
    """Adds a soft glow around the bright parts of an image.

    rgb is a float array (H, W, 3) in [0, 1]. The bright parts (OKLab-like
    luminance above ``threshold``) are blurred at several radii and added
    back with a screen blend, which never overshoots white.
    """
    from scipy.ndimage import gaussian_filter

    rgb = np.clip(np.asarray(rgb, dtype=float), 0, 1)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    weight = np.clip((lum - threshold) / (1 - threshold), 0, 1)[..., None]
    bright = rgb * weight
    out = rgb
    for s, k in zip(sigmas, strengths, strict=True):
        glow = np.stack([gaussian_filter(bright[..., c], s, mode="constant") for c in range(3)], -1)
        out = 1 - (1 - out) * (1 - k * glow)
    return np.clip(out, 0, 1)


def hex_colour(rgb):
    r, g, b = (int(round(255 * float(v))) for v in np.clip(rgb, 0, 1))
    return "#%02x%02x%02x" % (r, g, b)


def to_uint8(rgb):
    """Float RGB in [0, 1] to 8-bit, rounded. Matplotlib truncates float
    images, which leaves backgrounds one level off the figure colour: a
    faint box in a video."""
    return (np.clip(np.asarray(rgb, dtype=float), 0, 1) * 255 + 0.5).astype(np.uint8)


def surface_rgb():
    return to_rgb(SURFACE)


def symmetric_limit(values, quantile=0.995):
    """A colour limit for a signed field: a high quantile of |values|."""
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0
    lim = float(np.quantile(v, quantile))
    return lim if lim > 0 else float(v.max() or 1.0)
