"""Occupation of the two wells across the circulation family, stored to disk.

Panel (a) of the gauge figure used to be drawn from literals pasted into the
plotting script.  Two referees objected, and rightly: the paper's decisive
exhibit was not reproducible from the shipped results.  This script performs the
measurement and writes results/gauge_occupation.json, which the figure then
reads.

What is measured, at each circulation lambda and each volume, on the degenerate
member of the family (t = 0, both barriers exactly equal):

  * the peak ratio log pi(c_hi) - log pi(c_lo), whose limit is the amplitude
    difference, since the exponential cancels identically;
  * the basin mass ratio log(N_hi / N_lo), basins assigned by integrating the
    drift, which is what "occupation" means;
  * the mass on the box boundary and the mass whose basin assignment is
    ambiguous, so that both are bounded rather than assumed negligible.

It also checks the exact statement the manuscript needs.  The two wells of this
family share one Hessian of I, and the linear-noise covariance solving

    DF Sigma + Sigma DF^T + Q = 0

equals (Hess I)^{-1} at both of them for every lambda, even though DF itself
depends on lambda.  The local Gaussian term of the decomposition is therefore
identically zero here, which is why the whole occupation swing has to be the
nonlocal amplitude.  That is a stronger and more useful statement than the one
the manuscript made, and unlike that one it is true.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_jump import (  # noqa: E402
    JUMPS_2D,
    TiltedQuartic,
    check_positivity,
    drift,
    drift_jacobian,
    gauge_rates,
)
from measure_prefactor_ratio import adaptive_box, build  # noqa: E402

RESULTS = ROOT / "results"
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4]
VS = [240.0, 360.0, 480.0]

# The wells are hyperbolic with relaxation rates 0.72 and 1, so t = 25 leaves a
# residual displacement of order e^{-18}; `assign` checks the arrival rather
# than trusting this.
T_FLOW, DT = 25.0, 0.05

# Sites below this fraction of the total mass are not flowed.  They are not
# assumed to be negligible: the mass omitted is summed and reported, and it has
# to be far below the quantity being measured for the number to mean anything.
MASS_FLOOR = 1e-13


def flow_to_attractor(pot: TiltedQuartic, lam: float, c: np.ndarray) -> np.ndarray:
    """Fixed-step RK4 on the macroscopic drift, all points at once."""
    x = np.array(c, float, copy=True)
    f = lambda z: drift(pot, lam, z)  # noqa: E731
    for _ in range(int(round(T_FLOW / DT))):
        k1 = f(x)
        k2 = f(x + 0.5 * DT * k1)
        k3 = f(x + 0.5 * DT * k2)
        k4 = f(x + DT * k3)
        x = x + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def local_gaussian_term(pot: TiltedQuartic, lam: float) -> dict:
    """The local term of the decomposition, and the check that it vanishes.

    Sigma is obtained twice: from the Lyapunov equation, which knows about the
    lambda-dependent Jacobian, and as (Hess I)^{-1}, which does not.  They must
    agree, and the two wells must give the same answer.
    """
    lo, hi, _ = pot.wells_and_saddle()
    out = {}
    for name, c in (("lo", lo), ("hi", hi)):
        J = drift_jacobian(pot, lam, c)
        Q = np.zeros((2, 2))
        for nu, rate in zip(JUMPS_2D, gauge_rates(pot, lam)):
            nu = nu.astype(float)
            Q += float(rate(c[None, :])[0]) * np.outer(nu, nu)
        sigma = solve_continuous_lyapunov(J, -Q)
        h = 1e-5
        H = np.zeros((2, 2))
        for k in range(2):
            cp, cm = np.array(c, float), np.array(c, float)
            cp[k] += h
            cm[k] -= h
            H[:, k] = (pot.grad(cp[None, :])[0] - pot.grad(cm[None, :])[0]) / (2 * h)
        out[name] = {
            "logdet_sigma": float(np.log(np.linalg.det(sigma))),
            "lyapunov_vs_hessinv": float(
                np.abs(sigma - np.linalg.inv(0.5 * (H + H.T))).max()),
        }
    out["gaussian_log_ratio"] = 0.5 * (out["lo"]["logdet_sigma"]
                                       - out["hi"]["logdet_sigma"])
    return out


def measure_one(pot: TiltedQuartic, lam: float, V: float) -> dict:
    lo, hi, saddle = pot.wells_and_saddle()
    proc, c_box_lo, c_box_hi = build(pot, V, lam)
    pi, boundary = proc.stationary(V)

    sites = proc.coords()
    c = sites / V

    # Peak ratio at the lattice sites nearest the two wells.
    i_lo = int(np.argmin(np.linalg.norm(c - lo, axis=1)))
    i_hi = int(np.argmin(np.linalg.norm(c - hi, axis=1)))
    d_point = float(np.log(pi[i_hi]) - np.log(pi[i_lo]))

    # Basin masses.  Only sites carrying mass are flowed; the rest are counted
    # as omitted and reported.
    mass = np.where(np.isfinite(pi) & (pi > 0.0), pi, 0.0)
    total = mass.sum()
    carries = mass > MASS_FLOOR * total
    end = flow_to_attractor(pot, lam, c[carries])
    d_to_lo = np.linalg.norm(end - lo, axis=1)
    d_to_hi = np.linalg.norm(end - hi, axis=1)
    scale = float(np.linalg.norm(hi - lo))
    label = np.where(d_to_lo < d_to_hi, 0, 1)
    stranded = np.minimum(d_to_lo, d_to_hi) > 0.05 * scale
    w = mass[carries]
    n_lo = float(w[(label == 0) & ~stranded].sum() / total)
    n_hi = float(w[(label == 1) & ~stranded].sum() / total)
    d_basin = float(np.log(n_hi) - np.log(n_lo))

    near_saddle = np.linalg.norm(c - saddle, axis=1) < 0.15 * scale
    return {
        "V": V,
        "n_states": int(proc.n_states),
        "n_flowed": int(carries.sum()),
        "d_point": d_point,
        "d_basin": d_basin,
        "N_hi_over_N_lo": float(np.exp(d_basin)),
        "boundary_mass": float(boundary),
        "omitted_mass": float(1.0 - w.sum() / total),
        "stranded_mass": float(w[stranded].sum() / total),
        "near_saddle_mass": float(mass[near_saddle].sum() / total),
    }


def main() -> None:
    pot = TiltedQuartic(t=0.0)
    lo, hi, saddle = pot.wells_and_saddle()
    b_lo, b_hi = pot.barriers()
    print(f"degenerate member: wells {lo[0]:.4f} / {hi[0]:.4f}, saddle {saddle[0]:.4f}")
    print(f"barriers {b_lo:.12f} / {b_hi:.12f}  (difference {b_lo - b_hi:.2e})")
    print()

    out = {"potential": {"A": pot.A, "m": pot.m, "w": pot.w, "t": pot.t,
                         "B": pot.B, "y0": pot.y0},
           "barriers": [b_lo, b_hi], "Vs": VS, "families": {}}

    print("the local Gaussian term of the decomposition, from the rates alone")
    print(f"  {'lambda':>7}  {'gaussian log ratio':>18}  {'|Lyapunov - HessI^-1|':>21}")
    for lam in LAMS:
        g = local_gaussian_term(pot, lam)
        worst = max(g["lo"]["lyapunov_vs_hessinv"], g["hi"]["lyapunov_vs_hessinv"])
        print(f"  {lam:7.2f}  {g['gaussian_log_ratio']:18.3e}  {worst:21.3e}")
        out.setdefault("gaussian", {})[f"{lam:.2f}"] = g
    print("  -> zero at every lambda: the two wells have one Hessian, so the")
    print("     decomposition's local term cannot contribute to the swing.")
    print()

    for lam in LAMS:
        mins = check_positivity(pot, lam, adaptive_box(pot, min(VS))[1])
        if min(mins) <= 0.0:
            raise SystemExit(f"lambda={lam} makes a rate non-positive: {mins}")

    print("lattice measurement, exact stationary law")
    print(f"  {'lambda':>7} {'V':>6} {'states':>8} {'flowed':>8} {'peak ratio':>12}"
          f" {'basin ratio':>12} {'N_hi/N_lo':>10} {'bndry':>9} {'omit':>9}"
          f" {'strand':>9} {'sec':>6}", flush=True)
    for lam in LAMS:
        rows = []
        for V in VS:
            t0 = time.time()
            r = measure_one(pot, lam, V)
            r["seconds"] = time.time() - t0
            rows.append(r)
            print(f"  {lam:7.2f} {V:6.0f} {r['n_states']:8d} {r['n_flowed']:8d}"
                  f" {r['d_point']:12.5f} {r['d_basin']:12.5f}"
                  f" {r['N_hi_over_N_lo']:10.6f} {r['boundary_mass']:9.1e}"
                  f" {r['omitted_mass']:9.1e} {r['stranded_mass']:9.1e}"
                  f" {r['seconds']:6.1f}", flush=True)
        out["families"][f"{lam:.2f}"] = {"rows": rows}
        (RESULTS / "gauge_occupation.json").write_text(json.dumps(out, indent=2))

    path = RESULTS / "gauge_occupation.json"
    path.write_text(json.dumps(out, indent=2))
    print()
    print(f"written: {path}")


if __name__ == "__main__":
    main()
