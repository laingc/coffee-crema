import numpy as np
import pytest
from conftest import field_value, make_spacetime, write_coffee_like

from crema.field import SpacetimeField, point_clock, slice_clock
from crema.io import Spacetime, coffee_simulations, is_spacetime, load, load_coffee


def test_spacetime_round_trip(tmp_path, spacetime):
    path = tmp_path / "st.h5"
    spacetime.save(path)
    assert is_spacetime(path)
    st = Spacetime.load(path)
    np.testing.assert_array_equal(st.psi, spacetime.psi)
    np.testing.assert_array_equal(st.phase, spacetime.phase)
    assert st.phase_names == spacetime.phase_names
    assert st.attrs == spacetime.attrs
    assert st.r_min == -2.0 and st.l == 2
    assert isinstance(load(path), Spacetime)


def test_load_coffee_1d(tmp_path):
    x = np.linspace(-1, 1, 21)
    times = np.linspace(0, 1, 6)
    data = [np.stack([np.sin(x - t), np.cos(x - t)]) for t in times]
    path = write_coffee_like(tmp_path / "a.hdf", data, times, [x])
    assert coffee_simulations(path) == ["sim"]
    run = load_coffee(path)
    assert run.dim == 1 and run.nvar == 2
    assert run.data.shape == (6, 2, 21)
    np.testing.assert_allclose(run.times, times)
    np.testing.assert_allclose(run.axes[0], x)
    assert load_coffee(path, every=2).data.shape[0] == 3
    with pytest.raises(KeyError):
        load_coffee(path, sim="nope")


def test_load_coffee_2d(tmp_path):
    x, y = np.linspace(0, 1, 5), np.linspace(0, 2, 7)
    times = [0.0, 0.5]
    data = [np.ones((1, 5, 7)) * t for t in times]
    run = load_coffee(write_coffee_like(tmp_path / "b.hdf", data, times, [x, y]))
    assert run.dim == 2 and run.data.shape == (2, 1, 5, 7)
    np.testing.assert_allclose(run.axes[1], y)


def test_not_coffee(tmp_path):
    import h5py

    with h5py.File(tmp_path / "c.hdf", "w") as f:
        f["x"] = 1
    with pytest.raises(ValueError):
        coffee_simulations(tmp_path / "c.hdf")


def test_clocks(spacetime):
    tau = slice_clock(spacetime)
    assert tau[0] == pytest.approx(-1.0)
    assert np.all(np.diff(tau) > 0)
    assert point_clock(1.0, -0.5) == pytest.approx(-0.5)
    assert point_clock(-1.0, -1.5) == pytest.approx(-0.5)  # t = tau (2 - r)
    assert point_clock(0.0, 0.7) == pytest.approx(0.7)


def test_sampling_reproduces_slices(spacetime):
    f = SpacetimeField(spacetime)
    for i in (0, 5, 15, 25, len(f.tau) - 1):
        r, t = spacetime.r[i], spacetime.t[i]
        for k in (0, 4):
            np.testing.assert_allclose(f.sample(k, r, t), spacetime.psi[i, k], atol=1e-12)


def test_sampling_between_slices_is_close(spacetime):
    f = SpacetimeField(make_spacetime(N=401, n0=80, n1=80, n2=80))
    r = np.linspace(-1.9, 0.9, 50)
    for t in (-0.3, 0.45, 1.6):
        v = f.sample(2, r, np.full_like(r, t))
        # Within a slice spacing of I+ only the earlier slice reaches the
        # point, so the value comes from it alone: leave that strip out.
        ok = np.isfinite(v) & (r < 2.0 - t - 0.1)
        assert ok.sum() > 30
        np.testing.assert_allclose(v[ok], field_value(2, r[ok], t), atol=2e-2)


def test_sample_outside_is_nan(spacetime):
    f = SpacetimeField(spacetime)
    assert np.isnan(f.sample(0, 0.0, 3.5))  # beyond I+ for r = 0


def test_norm_component(spacetime):
    f = SpacetimeField(spacetime)
    expected = np.sqrt((spacetime.psi**2).sum(axis=1))
    np.testing.assert_allclose(f.component("norm"), expected)
    assert f.limit("norm") > 0
