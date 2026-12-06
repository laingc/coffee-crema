"""Reading COFFEE output.

Two kinds of file:

* **COFFEE HDF5 output**, as written by ``coffee.actions.SimOutput``. Groups
  are named after the data type and then the simulation:
  ``/Raw_Data/<sim>/<i>`` holds the fields at step i (shape (nvar, *grid)),
  ``/Time/<sim>/<i>`` the time and ``/Domain/<sim>/<i>`` the grid axes,
  concatenated, with their lengths in the attribute ``axes_shape``.
  :func:`load_coffee` reads one simulation into a :class:`Run`.

* **Spacetime files** (``crema-spacetime/1``), written by
  :meth:`Spacetime.save`, for evolutions whose grid moves or whose slices
  are not t = const in the plotting coordinates, such as the linearised
  spin-2 evolution from I- through the cylinder to I+. ``crema spin2``
  writes them from COFFEE's ``systems/LinearisedSpin2``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

SPACETIME_SCHEMA = "crema-spacetime/1"


# ---------------------------------------------------------------------------
# COFFEE HDF5 output


@dataclass
class Run:
    """One COFFEE simulation: fields on a fixed grid at a sequence of times."""

    name: str
    times: np.ndarray  # (nt,)
    data: np.ndarray  # (nt, nvar, *grid)
    axes: list  # one 1D array per grid dimension
    attrs: dict = field(default_factory=dict)

    @property
    def dim(self):
        return len(self.axes)

    @property
    def nvar(self):
        return self.data.shape[1]

    def __repr__(self):
        shape = "x".join(str(len(a)) for a in self.axes)
        return "<Run %r: %d steps, %d variable(s) on a %s grid, t in [%g, %g]>" % (
            self.name,
            len(self.times),
            self.nvar,
            shape,
            self.times[0],
            self.times[-1],
        )


def _sorted_keys(group):
    return sorted(group.keys(), key=lambda k: int(k))


def coffee_simulations(path):
    """Names of the simulations in a COFFEE HDF5 file."""
    import h5py

    with h5py.File(path, "r") as f:
        if "Raw_Data" not in f:
            raise ValueError("%s has no Raw_Data group: not COFFEE SimOutput data" % path)
        return list(f["Raw_Data"].keys())


def load_coffee(path, sim=None, every=1, group="Raw_Data"):
    """Reads one simulation of a COFFEE HDF5 file.

    sim: the simulation's name (default: the only one, or the first).
    every: keep every n-th step.
    group: the data group to read (Raw_Data, Exact_Data, Error_Exact, ...).
    """
    import h5py

    with h5py.File(path, "r") as f:
        if group not in f:
            raise ValueError("%s has no %s group" % (path, group))
        names = list(f[group].keys())
        if not names:
            raise ValueError("%s: %s is empty" % (path, group))
        name = sim if sim is not None else names[0]
        if name not in f[group]:
            raise KeyError("no simulation %r in %s (have: %s)" % (name, path, ", ".join(names)))
        g = f[group][name]
        keys = _sorted_keys(g)[::every]
        data = np.stack([np.asarray(g[k][()]) for k in keys])
        if data.ndim == 1:
            data = data[:, None]
        if "Time" in f and name in f["Time"]:
            tg = f["Time"][name]
            times = np.array([float(np.ravel(tg[k][()])[0]) for k in keys])
        else:
            times = np.arange(len(keys), dtype=float)
        if "Domain" in f and name in f["Domain"]:
            d = f["Domain"][name][keys[0]]
            flat = np.asarray(d[()])
            shape = np.atleast_1d(d.attrs.get("axes_shape", [flat.size]))
            axes, start = [], 0
            for n in shape:
                axes.append(flat[start : start + int(n)])
                start += int(n)
        else:
            axes = [np.arange(n, dtype=float) for n in data.shape[2:]]
        attrs = {"file": str(path), "group": group, "simulations": names}
    return Run(name=name, times=times, data=data, axes=axes, attrs=attrs)


# ---------------------------------------------------------------------------
# Spacetime files


@dataclass
class Spacetime:
    """Slices of an evolution of several fields on a one-dimensional grid.

    Each slice i has its own coordinates: t[i] and r[i] (both shape (N,)),
    so slices may be tilted (t varying along the slice) or the grid may move.
    psi[i] has shape (nfields, N). Optionally the fields on future null
    infinity: scri_t (nt,) and scri (nt, nfields).
    """

    t: np.ndarray  # (ns, N)
    r: np.ndarray  # (ns, N)
    psi: np.ndarray  # (ns, nf, N)
    phase: np.ndarray  # (ns,) int: index into phase_names
    phase_names: list
    scri_t: np.ndarray | None = None
    scri: np.ndarray | None = None
    attrs: dict = field(default_factory=dict)

    @property
    def nslices(self):
        return self.psi.shape[0]

    @property
    def nfields(self):
        return self.psi.shape[1]

    @property
    def r_min(self):
        return float(self.attrs.get("r_min", np.nanmin(self.r)))

    @property
    def l(self):
        return int(self.attrs.get("l", 2))

    def front_time(self, i):
        """The slice's time at each grid point (its 'time front')."""
        return self.t[i]

    def save(self, path):
        import h5py

        with h5py.File(path, "w") as f:
            f.attrs["schema"] = SPACETIME_SCHEMA
            f.attrs["attrs"] = json.dumps(self.attrs)
            f.attrs["phase_names"] = json.dumps(list(self.phase_names))
            for k in ("t", "r", "psi", "phase"):
                f.create_dataset(k, data=getattr(self, k), compression="gzip", shuffle=True)
            if self.scri_t is not None:
                f.create_dataset("scri_t", data=self.scri_t)
                f.create_dataset("scri", data=self.scri)

    @classmethod
    def load(cls, path):
        import h5py

        with h5py.File(path, "r") as f:
            schema = f.attrs.get("schema", "")
            if schema != SPACETIME_SCHEMA:
                raise ValueError("%s is not a crema spacetime file (schema %r)" % (path, schema))
            kw = {k: np.asarray(f[k][()]) for k in ("t", "r", "psi", "phase")}
            scri_t = np.asarray(f["scri_t"][()]) if "scri_t" in f else None
            scri = np.asarray(f["scri"][()]) if "scri" in f else None
            return cls(
                **kw,
                phase_names=json.loads(f.attrs["phase_names"]),
                scri_t=scri_t,
                scri=scri,
                attrs=json.loads(f.attrs["attrs"]),
            )

    def __repr__(self):
        return "<Spacetime %r: %d slices of %d fields on %d points, r_min = %g>" % (
            self.attrs.get("title", ""),
            self.nslices,
            self.nfields,
            self.psi.shape[2],
            self.r_min,
        )


def is_spacetime(path):
    import h5py

    with h5py.File(path, "r") as f:
        return f.attrs.get("schema", "") == SPACETIME_SCHEMA


def load(path):
    """Loads a spacetime file or a COFFEE HDF5 file, whichever it is."""
    return Spacetime.load(path) if is_spacetime(path) else load_coffee(path)
