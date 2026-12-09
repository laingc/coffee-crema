import numpy as np
import pytest

from crema import style
from crema.panels import colourise, colourise_magnitude, stretch


def test_espresso_is_diverging_with_dark_neutral_middle():
    c = style.espresso_colours(257)
    assert np.all((c >= 0) & (c <= 1))
    L = style.oklch_lightness(c)
    mid = len(L) // 2
    assert L[mid] == pytest.approx(style.DIVERGING_MID_L, abs=0.01)
    # Each arm brightens outwards (the two arms share the middle entry).
    assert np.all(np.diff(L[mid:]) >= -1e-9)
    assert np.all(np.diff(L[: mid + 1]) <= 1e-9)
    assert L[0] > 0.9 and L[-1] > 0.9
    # The middle is neutral, the ends are not.
    assert np.ptp(c[mid]) < 0.02
    assert np.ptp(c[0]) > 0.05 and np.ptp(c[-1]) > 0.05
    # The ends are on different sides of the hue circle: blue against amber.
    assert c[0][2] > c[0][0] and c[-1][0] > c[-1][2]


def test_latte_is_diverging_with_light_neutral_middle():
    c = style.latte_colours(257)
    assert np.all((c >= 0) & (c <= 1))
    L = style.oklch_lightness(c)
    mid = len(L) // 2
    assert L[mid] == pytest.approx(style.LATTE_MID_L, abs=0.01)
    # Each arm darkens outwards, and the two arms match in lightness.
    assert np.all(np.diff(L[mid:]) <= 1e-9)
    assert np.all(np.diff(L[:mid]) >= -1e-9)
    np.testing.assert_allclose(L[:mid][::-1], L[mid:], atol=0.01)
    assert L[0] < 0.45 and L[-1] < 0.45
    # The middle is neutral, the ends are not: blue below, amber above.
    assert np.ptp(c[mid]) < 0.02
    assert c[0][2] > c[0][0] + 0.2 and c[-1][0] > c[-1][2] + 0.2


def test_crema_is_sequential():
    c = style.crema_colours(256)
    assert np.all((c >= 0) & (c <= 1))
    assert np.all(np.diff(style.oklch_lightness(c)) > 0)


def test_oklch_is_in_gamut():
    rgb = style.oklch(0.7, 0.4, 150)  # far outside sRGB: mapped by chroma
    assert np.all((np.asarray(rgb) >= 0) & (np.asarray(rgb) <= 1))


def test_stretch():
    assert stretch(0.0, 1.0) == 0.0
    assert stretch(1.0, 1.0) == pytest.approx(1.0, abs=1e-12)
    assert stretch(-1.0, 1.0, decades=3) == pytest.approx(-1.0, abs=1e-12)
    # The asinh stretch lifts weak values far more than the power law.
    assert stretch(1e-3, 1.0, decades=3) > 5 * stretch(1e-3, 1.0)
    # Monotone, and bounded by the shoulder.
    x = np.linspace(-5, 5, 1001)
    for d in (None, 2.0):
        y = stretch(x, 1.0, decades=d)
        assert np.all(np.diff(y) >= 0) and np.all(np.abs(y) <= 1)
    assert stretch(np.nan, 1.0) == 0.0


def test_colourise_shapes():
    v = np.linspace(-1, 1, 12).reshape(3, 4)
    assert colourise(v, 1.0).shape == (3, 4, 3)
    assert colourise_magnitude(np.abs(v), 1.0).shape == (3, 4, 3)


def test_to_uint8_rounds():
    s = style.to_uint8(style.surface_rgb())
    assert style.hex_colour(s / 255.0).lower() == style.SURFACE.lower()


def test_bloom_keeps_range_and_brightens():
    img = np.zeros((40, 40, 3))
    img[18:22, 18:22] = 1.0
    out = style.bloom(img)
    assert out.shape == img.shape
    assert out.min() >= 0 and out.max() <= 1
    assert out[10, 20].sum() > 0  # the glow spreads
