"""Runs the linearised spin-2 evolutions of arXiv:2608.01541 with COFFEE and
writes them as crema spacetime files.

Needs COFFEE (``pip install coffeegrinder``, with ``[jax]`` for the JAX
backend) and a checkout of the COFFEE repository, whose
``systems/LinearisedSpin2`` holds the paper's systems and data:

    crema spin2 scattering --coffee-gr ../coffee-gr --out scattering.h5
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..io import Spacetime

DATASETS = {
    "scattering": dict(
        title="Scattering of a gravitational wave",
        paper="Fig. 17",
        r_min=-2.0,
        bc="reflective",
        N=801,
        description=(
            "Exact data on I- with psi_4 = sin^6(pi rh)/100 on 1 < rh < 2. The wave "
            "comes in from I-, reflects off the boundary at rh = 3 and leaves "
            "through I+."
        ),
    ),
    "piecewise": dict(
        title="Piecewise polynomial data",
        paper="Fig. 18",
        r_min=-7.0,
        bc="reflective",
        N=1201,
        description="The piecewise polynomial data of Appendix A on 1 <= rh <= 7.",
    ),
    "bumps": dict(
        title="Data computed on past null infinity",
        paper="Fig. 16",
        r_min=-1.0,
        bc="reflective",
        N=601,
        description=(
            "psi_0 on I- given by the bump functions of Eq. (74); psi_1 ... psi_4 "
            "computed on I- by integrating the transport equations (Part A)."
        ),
    ),
    "exact": dict(
        title="The exact solution",
        paper="Fig. 15",
        r_min=-2.0,
        bc="exact",
        N=601,
        description="The exact solution of Eq. (83), with exact boundary data.",
    ),
}

PHASES = ["horizontal gauge from I-", "diagonal gauge", "grid fitted to I+"]


def _import_paper_code(coffee_gr):
    sysdir = Path(coffee_gr).expanduser().resolve() / "systems" / "LinearisedSpin2"
    if not (sysdir / "drivers.py").exists():
        raise FileNotFoundError(
            "%s has no systems/LinearisedSpin2: pass --coffee-gr, the path of a "
            "checkout of https://github.com/coffee-gr/coffee" % coffee_gr
        )
    sys.path.insert(0, str(sysdir))
    import drivers
    import initial_data
    import spin2

    return drivers, initial_data, spin2


def _psi_minus(name, N, r_min, drivers, idata, spin2):
    if name == "scattering":
        return idata.scattering_data
    if name == "piecewise":
        return idata.piecewise_polynomial_data
    if name == "exact":
        return lambda rh: np.asarray(spin2.exact_solution(-1.0, 1.0 - rh, "horizontal"))
    if name == "bumps":
        x = np.linspace(r_min, 1.0, N)
        data = drivers.scri_minus_data_on_grid(idata.psi0_bumps("74"), 1.0 - x, l=2)
        return lambda rh: data
    raise KeyError(name)


def _drop_repeats(t, r, psi):
    """Drops slices identical in position to the one before (the end of one
    phase is recorded again as the start of the next)."""
    keep = [0]
    for i in range(1, len(t)):
        j = keep[-1]
        if not (np.allclose(t[i], t[j], atol=1e-12) and np.allclose(r[i], r[j], atol=1e-12)):
            keep.append(i)
    return t[keep], r[keep], psi[keep]


def _phases(t, r):
    """The phase of each slice: 0 while the slices are tilted (horizontal
    gauge), 1 on the fixed grid up to t = 1, 2 once the grid follows I+."""
    phase = np.zeros(len(t), dtype=np.int8)
    p = 0
    for i in range(len(t)):
        flat = np.ptp(t[i]) < 1e-12
        if p == 0 and flat and t[i, 0] > 0:
            p = 1
        if p == 1 and (t[i, 0] > 1 + 1e-12 or r[i, -1] < 1 - 1e-12):
            p = 2
        phase[i] = p
    return phase


def _git_describe(path):
    try:
        return subprocess.run(
            ["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(dataset, coffee_gr, N=None, slices=300, backend="numpy", cfl=0.25, out=None):
    """Runs one data set and returns (and optionally saves) its Spacetime."""
    spec = dict(DATASETS[dataset])
    N = int(N or spec["N"])
    if backend == "jax":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import coffee
    from coffee.backend import backend as be

    be.set_backend(backend)
    drivers, idata, spin2 = _import_paper_code(coffee_gr)
    r_min = spec["r_min"]
    psi_minus = _psi_minus(dataset, N, r_min, drivers, idata, spin2)

    t0 = time.time()
    # The paper's timestep() divides by 1 + t k', which vanishes at the
    # corner where I- meets the cylinder; the minimum it takes is still
    # finite, so the warning is noise.
    with np.errstate(divide="ignore"):
        res = drivers.evolve_through_cylinder(
            psi_minus, N=N, r_min=r_min, CFL=cfl, bc=spec["bc"], n_scri=400, n_slices=slices
        )
    seconds = time.time() - t0

    # The data on I- itself, in the diagonal gauge, as the first slice.
    x = np.linspace(r_min, 1.0, N)
    rh = 1.0 - x
    first = (-(1.0 + rh), x, np.asarray(psi_minus(rh)) / (1.0 + rh) ** 3)
    all_slices = [first] + list(res.slices)
    t = np.stack([np.broadcast_to(np.asarray(s[0], dtype=float), x.shape) for s in all_slices])
    r = np.stack([np.asarray(s[1], dtype=float) for s in all_slices])
    psi = np.stack([np.asarray(s[2], dtype=float) for s in all_slices])
    t, r, psi = _drop_repeats(t, r, psi)
    phase = _phases(t, r)

    st = Spacetime(
        t=t,
        r=r,
        psi=psi,
        phase=phase.astype(np.int8),
        phase_names=PHASES,
        scri_t=np.asarray(res.scri_t),
        scri=np.asarray(res.scri),
        attrs=dict(
            dataset=dataset,
            title=spec["title"],
            paper="arXiv:2608.01541, " + spec["paper"],
            description=spec["description"],
            N=N,
            r_min=r_min,
            l=2,
            bc=spec["bc"],
            CFL=cfl,
            gauge="diagonal",
            steps=int(sum(res.steps.values())),
            seconds=round(seconds, 2),
            backend=backend,
            coffee=coffee.__version__,
            coffee_gr=_git_describe(coffee_gr),
        ),
    )
    if out:
        st.save(out)
    return st
