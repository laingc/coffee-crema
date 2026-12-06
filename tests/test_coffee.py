"""Tests against COFFEE itself. Skipped when COFFEE is not installed; the
spin-2 test also needs a checkout of the COFFEE repository, named by the
environment variable COFFEE_GR."""

import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from crema.io import load_coffee

pytest.importorskip("coffee")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_wave2d_example_output_loads(tmp_path, monkeypatch):
    out = tmp_path / "w.hdf"
    monkeypatch.setattr(
        sys, "argv", ["wave2d.py", "--out", str(out), "-N", "24", "--t-end", "0.5", "--frames", "5"]
    )
    runpy.run_path(str(EXAMPLES / "wave2d.py"), run_name="__main__")
    run = load_coffee(out)
    assert run.name == "wave2d"
    assert run.dim == 2 and run.nvar == 3
    assert run.data.shape[2:] == (25, 25)
    assert run.times[0] == 0.0 and run.times[-1] > 0.3
    assert np.all(np.isfinite(run.data))
    np.testing.assert_allclose(run.axes[0][[0, -1]], [-1.0, 1.0])


@pytest.mark.skipif(not os.environ.get("COFFEE_GR"), reason="COFFEE_GR not set")
def test_spin2_bridge(tmp_path):
    from crema.bridges import spin2
    from crema.field import SpacetimeField

    st = spin2.run("scattering", os.environ["COFFEE_GR"], N=101, slices=20, out=tmp_path / "s.h5")
    assert st.psi.shape[1:] == (5, 101)
    assert set(np.unique(st.phase)) == {0, 1, 2}
    assert np.all(np.diff(st.phase) >= 0)
    f = SpacetimeField(st)  # raises if the slices are out of clock order
    assert f.tau_start == pytest.approx(-1.0)
    assert f.tau_end > 3.0
    assert np.all(np.isfinite(st.psi))
