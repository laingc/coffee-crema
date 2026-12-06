import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from crema.bridges.spin2 import PHASES  # noqa: E402
from crema.io import Spacetime  # noqa: E402


def field_value(k, r, t):
    """The synthetic field: smooth, different for every component."""
    return (k + 1) * np.sin(3.0 * r + 2.0 * t + k)


def make_spacetime(r_min=-2.0, N=41, n0=12, n1=10, n2=12):
    """A spacetime with the slice structure of the spin-2 runs: tilted slices
    from I- to t = 0, flat slices to t = 1, then a grid that follows I+."""
    t, r, phase = [], [], []
    x = np.linspace(r_min, 1.0, N)
    for tau in np.linspace(-1.0, 0.0, n0):
        r.append(x)
        t.append(tau * (2.0 - x))
        phase.append(0)
    for tau in np.linspace(0.0, 1.0, n1 + 1)[1:]:
        r.append(x)
        t.append(np.full(N, tau))
        phase.append(1)
    t_max = 2.0 - r_min
    for tau in np.linspace(1.0, t_max - 0.05, n2 + 1)[1:]:
        xs = np.linspace(r_min, 2.0 - tau, N)
        r.append(xs)
        t.append(np.full(N, tau))
        phase.append(2)
    t, r = np.array(t), np.array(r)
    psi = np.stack(
        [np.stack([field_value(k, r[i], t[i]) for k in range(5)]) for i in range(len(t))]
    )
    scri_t = np.linspace(1.0, t_max, 50)
    scri = np.stack([field_value(k, 2.0 - scri_t, scri_t) for k in range(5)], axis=1)
    return Spacetime(
        t=t,
        r=r,
        psi=psi,
        phase=np.array(phase, dtype=np.int8),
        phase_names=PHASES,
        scri_t=scri_t,
        scri=scri,
        attrs=dict(title="Synthetic", r_min=r_min, l=2, N=N, coffee="test", paper="none"),
    )


@pytest.fixture
def spacetime():
    return make_spacetime()


def write_coffee_like(path, data, times, axes, name="sim"):
    """Writes data in the layout of COFFEE's SimOutput."""
    import h5py

    with h5py.File(path, "w") as f:
        for i, (u, t) in enumerate(zip(data, times, strict=True)):
            f.create_dataset("Raw_Data/%s/%d" % (name, i), data=u)
            f.create_dataset("Time/%s/%d" % (name, i), data=np.array([t]))
            d = f.create_dataset("Domain/%s/%d" % (name, i), data=np.concatenate(axes))
            d.attrs["axes_shape"] = np.array([len(a) for a in axes])
    return path
