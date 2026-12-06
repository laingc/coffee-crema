"""A 2D wave equation in a box with COFFEE, written with SimOutput.

The wave equation phi_tt = phi_xx + phi_yy as the first-order system

    pi_t  = d_x psi_x + d_y psi_y,
    psi_x_t = d_x pi,
    psi_y_t = d_y pi,

with pi = phi_t and psi = grad phi, discretised with the summation-by-parts
operator D42. The walls reflect (pi = 0), imposed weakly (SAT) on the
incoming characteristic at each edge. Two Gaussian pulses start at rest and
interfere.

    python examples/wave2d.py --out data/wave2d.hdf
    crema render data/wave2d.hdf --out out/wave2d.mp4
"""

from __future__ import annotations

import argparse
import time

import h5py
import numpy as np
from coffee import actions, grid, ibvp, solvers
from coffee.diffop.sbp import sbp
from coffee.settings import be
from coffee.system import System
from coffee.tslices import tslices


class Wave2D(System):
    def __init__(self, D, CFL=0.25, tau=1.0, pulses=None):
        super().__init__()
        self.D = D
        self.CFL = CFL
        self.tau = tau
        self.numvar = 3
        self.pulses = pulses or [(-0.35, -0.2, 0.09, 1.0), (0.4, 0.3, 0.06, -0.8)]

    def initial_data(self, t0, grid):
        x, y = grid.meshes
        pi = 0.0 * x
        for x0, y0, w, a in self.pulses:
            pi = pi + a * be.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * w**2))
        return tslices.TimeSlice([pi, 0.0 * x, 0.0 * x], grid, time=t0)

    def evaluate(self, t, U):
        pi, px, py = U.data
        dx, dy = U.domain.step_sizes
        D = self.D
        dpi = D(px, dx, axis=0) + D(py, dy, axis=1)
        dpx = D(pi, dx, axis=0)
        dpy = D(pi, dy, axis=1)

        # SAT on the incoming characteristic of each wall, with the reflecting
        # condition pi = 0 there. At x = a the incoming field is pi - psi_x
        # and its boundary value -(pi + psi_x), so the mismatch is 2 pi; it
        # feeds back as +-1/2 into pi and psi_x (likewise at the other walls).
        hx = abs(D.penalty_boundary(dx, "left")[0])
        hy = abs(D.penalty_boundary(dy, "left")[0])
        k = self.tau
        left, right = (0, slice(None)), (-1, slice(None))
        bottom, top = (slice(None), 0), (slice(None), -1)
        dpi = be.at_add(dpi, left, -k * hx * pi[0, :])
        dpx = be.at_add(dpx, left, k * hx * pi[0, :])
        dpi = be.at_add(dpi, right, -k * hx * pi[-1, :])
        dpx = be.at_add(dpx, right, -k * hx * pi[-1, :])
        dpi = be.at_add(dpi, bottom, -k * hy * pi[:, 0])
        dpy = be.at_add(dpy, bottom, k * hy * pi[:, 0])
        dpi = be.at_add(dpi, top, -k * hy * pi[:, -1])
        dpy = be.at_add(dpy, top, -k * hy * pi[:, -1])
        return tslices.TimeSlice([dpi, dpx, dpy], U.domain, time=t)

    def timestep(self, U):
        return self.CFL * min(U.domain.step_sizes)


def energy(U, dx, dy):
    return 0.5 * float(sum(np.sum(np.asarray(f) ** 2) for f in U.data)) * dx * dy


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/wave2d.hdf")
    p.add_argument("-N", type=int, default=192, help="grid intervals per side (default 192)")
    p.add_argument("--t-end", type=float, default=4.0)
    p.add_argument("--frames", type=int, default=200, help="about this many steps are written")
    p.add_argument("--backend", default="numpy", choices=["numpy", "jax"])
    args = p.parse_args(argv)

    be.set_backend(args.backend)
    system = Wave2D(sbp.D42())
    g = grid.UniformCart((args.N, args.N), [[-1.0, 1.0], [-1.0, 1.0]])
    dt = system.CFL * 2.0 / args.N
    steps = int(np.ceil(args.t_end / dt))
    every = max(1, steps // args.frames)
    solver = solvers.RungeKutta4(system)
    kinds = [
        actions.SimOutput.Data(),
        actions.SimOutput.Times(),
        actions.SimOutput.System(),
        actions.SimOutput.Domains(),
    ]
    t0 = time.time()
    with h5py.File(args.out, "w") as f:
        hdf = actions.SimOutput(f, solver, system, g, kinds, frequency=every, name="wave2d")
        problem = ibvp.IBVP(solver, system, g, action=[hdf], maxIteration=10**7)
        U = problem.run(0.0, args.t_end)
    dx, dy = g.step_sizes
    print(
        "%d steps in %.1f s, energy %.6f -> %.6f, written to %s"
        % (
            problem.iteration,
            time.time() - t0,
            energy(system.initial_data(0.0, g), dx, dy),
            energy(U, dx, dy),
            args.out,
        )
    )


if __name__ == "__main__":
    main()
