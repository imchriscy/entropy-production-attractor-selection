"""Calibrate the transport-PDE solver where the quasipotential is known exactly.

On the gauge family I is chosen rather than solved for, so grad I and Hess I are exact
and the only thing under test is the claim of `amplitude_pde`: that

    b . grad phi = - div b + (1/2) Tr(Q Hess I)

can be solved by least squares in a polynomial basis over collocation points, with the
normalisation phi(x*) = 0 supplied by centring rather than by a constraint, and that the
result agrees with integrating the same equation along its characteristic.

The reference numbers come from `vanvleck`, which integrates the characteristic
backwards from the saddle and reproduces the lattice imbalance log(N_hi/N_lo) at
lambda = 0.4 to three decimals.  Agreement here therefore tests the PDE route against
both an independent numerical method and a measurement.

If this disagrees, the fault is in the PDE machinery.  If it agrees, then any
disagreement on the toggle switch is a statement about the accuracy of the fitted I,
which is a different and more tractable problem.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from amplitude_pde import _monomial_gradients
from gauge_jump import JUMPS_2D, TiltedQuartic, gauge_rates
from toggle_hj import PolyField
from transport import hessian_of, instanton_field, transport_rhs
from vanvleck import trace_instanton


def box_points(well, saddle, n=40, half_y=0.45, over=0.25):
    """A grid covering the well-to-saddle segment, stopping short of the saddle.

    Stopping short matters: the collocation set may reach the saddle but should not
    cross it, because beyond it grad I belongs to the other branch.  Here I is global,
    so the cut is only about keeping the two branches' fits comparable with the toggle
    case, where it is forced.
    """
    x_lo, x_hi = sorted((well[0], saddle[0]))
    span = x_hi - x_lo
    xs = np.linspace(x_lo - over * span, x_hi + over * span, n)
    ys = np.linspace(well[1] - half_y, well[1] + half_y, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], axis=1)


def phi_by_pde(pot, lam, well, saddle, degree=6, n=40, rcond=None):
    rates = gauge_rates(pot, lam)
    jumps = np.asarray(JUMPS_2D, float)
    pts = box_points(well, saddle, n=n)

    b, _ = instanton_field(jumps, rates, pot.grad(pts), pts)
    R = transport_rhs(jumps, rates, pot.grad, lambda z: hessian_of(pot, z), pts)

    scale = float(np.linalg.norm(np.asarray(saddle, float) - np.asarray(well, float)))
    field = PolyField(degree, well, scale=scale)
    A = np.einsum("ni,nki->nk", b, _monomial_gradients(field, pts))
    coef, *_ = np.linalg.lstsq(A, R, rcond=rcond)
    res = A @ coef - R
    return {
        "d_phi": float(field.value(coef, np.asarray(saddle, float)[None, :])[0]),
        "rms": float(np.sqrt(np.mean(res ** 2))),
        "rms_relative": float(np.sqrt(np.mean(res ** 2)) / np.abs(R).mean()),
        "cond": float(np.linalg.cond(A)),
        "n_points": len(pts),
    }


def main():
    pot = TiltedQuartic(t=0.0)
    lo, hi, saddle = pot.wells_and_saddle()
    print("=== transport PDE against characteristic integration, gauge family ===")
    print(f"wells x = {lo[0]:.3f} / {hi[0]:.3f}, saddle x = {saddle[0]:.3f}, "
          f"barriers equal to {pot.barriers()[0]:.8f}")
    print()
    lattice = {0.0: -0.00000, 0.2: -0.22341, 0.4: -0.39082}

    for lam in (0.0, 0.2, 0.4):
        ode_lo, *_ = trace_instanton(pot, lam, saddle, lo)
        ode_hi, *_ = trace_instanton(pot, lam, saddle, hi)
        print(f"lambda = {lam}")
        print(f"  characteristic : d_phi(S,lo) {ode_lo:+.6f}   d_phi(S,hi) {ode_hi:+.6f}"
              f"   phi_hi - phi_lo {ode_lo - ode_hi:+.6f}"
              f"   (lattice {lattice[lam]:+.6f})")
        for degree in (4, 5, 6, 7, 8):
            r_lo = phi_by_pde(pot, lam, lo, saddle, degree=degree)
            r_hi = phi_by_pde(pot, lam, hi, saddle, degree=degree)
            pred = r_lo["d_phi"] - r_hi["d_phi"]
            print(f"  PDE degree {degree}  : d_phi(S,lo) {r_lo['d_phi']:+.6f}"
                  f"   d_phi(S,hi) {r_hi['d_phi']:+.6f}"
                  f"   phi_hi - phi_lo {pred:+.6f}"
                  f"   err vs char {pred - (ode_lo - ode_hi):+.2e}"
                  f"   resid {r_lo['rms_relative']:.1e}/{r_hi['rms_relative']:.1e}"
                  f"   cond {r_lo['cond']:.0e}")
        print()


if __name__ == "__main__":
    main()
