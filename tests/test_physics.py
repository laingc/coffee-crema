import numpy as np
import pytest
from scipy.integrate import quad

from crema.physics import (
    Conformal,
    display_radius,
    radius_to_r,
    spin_weight,
    swsh,
    wigner_d,
)


def test_spin_weights():
    assert [spin_weight(k) for k in range(5)] == [2, 1, 0, -1, -2]


@pytest.mark.parametrize("s", [-2, -1, 0, 1, 2])
@pytest.mark.parametrize("l", [2, 3])
def test_swsh_unit_norm(s, l):
    norm, _ = quad(lambda th: 2 * np.pi * swsh(s, l, th) ** 2 * np.sin(th), 0, np.pi)
    assert norm == pytest.approx(1.0, rel=1e-10)


def test_swsh_orthogonal_in_l():
    val, _ = quad(lambda th: swsh(1, 2, th) * swsh(1, 3, th) * np.sin(th), 0, np.pi)
    assert abs(val) < 1e-12


def test_swsh_closed_forms():
    th = np.linspace(0.05, np.pi - 0.05, 31)
    y0 = np.sqrt(5 / (16 * np.pi)) * (3 * np.cos(th) ** 2 - 1)
    y2 = np.sqrt(15 / (32 * np.pi)) * np.sin(th) ** 2
    y1 = np.sqrt(15 / (8 * np.pi)) * np.sin(th) * np.cos(th)
    np.testing.assert_allclose(swsh(0, 2, th), y0, atol=1e-13)
    for s in (2, -2):
        np.testing.assert_allclose(np.abs(swsh(s, 2, th)), y2, atol=1e-13)
    for s in (1, -1):
        np.testing.assert_allclose(np.abs(swsh(s, 2, th)), np.abs(y1), atol=1e-13)


def test_wigner_d_is_orthogonal():
    beta = 0.7
    l = 2
    d = np.array([[wigner_d(l, mp, m, beta) for m in range(-l, l + 1)] for mp in range(-l, l + 1)])
    np.testing.assert_allclose(d @ d.T, np.eye(2 * l + 1), atol=1e-12)


def test_conformal_geometry():
    g = Conformal(-2.0)
    assert g.t_max == 4.0
    assert g.scri_plus(1.0) == 1.0 and g.scri_minus(1.0) == -1.0
    assert g.contains(0.0, 0.0)
    assert not g.contains(0.0, 2.5)  # beyond I+
    assert not g.contains(1.5, 0.0)  # beyond the cylinder
    r, t = g.outline()
    assert np.all(g.contains(r, t, tol=1e-9))


def test_display_radius_round_trip():
    r = np.linspace(-2.0, 1.0, 11)
    d = display_radius(r, -2.0)
    assert d[0] == pytest.approx(0.18) and d[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(radius_to_r(d, -2.0), r, atol=1e-12)
