"""Why the second toggle network returns no instanton.

The first network's amplitude now comes out of the rates alone to 0.11 sigma of the
lattice value, but the same pipeline on the second parameter set returns nothing: a
leg fails to reach its well and the prediction is undefined.  This checks the three
things that can cause that, cheaply and with hard limits on the integration, because
the failure mode itself is an integrator that never terminates.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scipy.integrate import solve_ivp

from toggle import Toggle, JUMPS_2D
from instanton import JumpHamiltonian
from amplitude_pde import (focused_points, solve_hj_newton_ladder,
                           local_hamiltonian_data)

NETWORKS = {"beta2_gamma3": (1.960931, 2.0, 2.0, 3.0),
            "beta15_gamma4": (2.0237879, 2.2, 1.5, 4.0)}


def main():
    for name, params in NETWORKS.items():
        tog = Toggle(*params)
        lo, saddle, hi = tog.classify()
        rates = tog.rate_list()
        jumps = np.asarray(JUMPS_2D, float)
        ham = JumpHamiltonian(jumps, rates)
        B = ham.jac_drift(saddle)
        Q0 = ham.Q0(saddle)
        eig = np.linalg.eigvals(B).real
        mu_u, mu_s = float(eig.max()), float(-eig.min())
        print(f"=== {name}  a1={params[0]} a2={params[1]} "
              f"beta={params[2]} gamma={params[3]}")
        print(f"  lo {np.round(lo, 4)}  saddle {np.round(saddle, 4)}  "
              f"hi {np.round(hi, 4)}")
        print(f"  |S-lo| {np.linalg.norm(saddle - lo):.3f}  "
              f"|S-hi| {np.linalg.norm(saddle - hi):.3f}  "
              f"mu_u {mu_u:.4f}  mu_s {mu_s:.4f}  ratio {mu_s / mu_u:.2f}")

        ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((2, 2)), -B.T]]))
        for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
            t0 = time.time()
            pts = focused_points(tog, ham, well, saddle, other, n_grid=40, depth=0.7)
            field, coef, info = solve_hj_newton_ladder(
                tog, well, saddle, other, degree=10, pts=pts,
                pin_saddle=True, w_grad=0.0)
            v = evec[:, int(np.argmin(np.abs(ev + mu_u)))].real
            v = v[:2] / np.linalg.norm(v[:2])
            if v @ (well - saddle) < 0:
                v = -v

            def rhs(s, c):
                return -local_hamiltonian_data(
                    jumps, rates, c, field.grad(coef, c[None, :])[0])[0]

            def hit(s, c):
                return float(np.linalg.norm(c - well) - 2e-4)

            def stray(s, c):
                """Give up early if the path leaves the region the fit describes."""
                return float(2.5 * np.linalg.norm(saddle - well)
                             - np.linalg.norm(c - saddle))

            hit.terminal = stray.terminal = True
            hit.direction = stray.direction = -1
            sol = solve_ivp(rhs, (0.0, 150.0), saddle + 1e-4 * v, method="DOP853",
                            rtol=1e-8, atol=1e-10, events=(hit, stray))
            end = sol.y[:, -1]
            print(f"  {tag}: {info['n_points']} points  barrier "
                  f"{float(field.value(coef, saddle[None, :])[0]):.6f}  HJ "
                  f"{info['hj_rms_relative']:.1e}  |  reached "
                  f"{bool(sol.t_events[0].size)}  strayed "
                  f"{bool(sol.t_events[1].size)}  end {np.round(end, 4)}  "
                  f"dist {np.linalg.norm(end - well):.2e}  s {sol.t[-1]:.0f}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
