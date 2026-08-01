"""Entropy production against the truth, at the Maxwell point of the Schlogl model.

Endres's worked case is the Schlogl model, so that is where the claim should be
met.  Three things are established, in order.

  1. The closed forms are right.  The occupation ratio predicted from the
     amplitude and the two Gaussian widths is compared with the exact stationary
     law of the chain, extrapolated in 1/V.

  2. Entropy production picks the wrong attractor.  At the Maxwell point the
     exponential order cancels identically, so whatever decides is subexponential.
     Entropy production is larger at the high state in every member of the
     family, by orders of magnitude, while the low state holds most of the mass.

  3. The value of sigma is not a property of the process anyway.  Splitting each
     total between two fuels leaves the generator exactly unchanged while moving
     sigma at both wells; local detailed balance is verified for every member, so
     each is a legitimate open network and not a relabelling.  The reachable
     interval of sigma_lo/sigma_hi is mapped by optimisation.

Point 3 does not rescue the principle at point 2: in one species the interval
never reaches unity, because both wells lie on the same side of every class's
equilibrium concentration, so the ranking is robust and robustly wrong.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from schlogl_crn import Schlogl, SchloglCRN, maxwell_point, symmetric  # noqa: E402

RESULTS = ROOT / "results"
FRACS = [0.25, 0.30, 0.35, 0.40, 0.45]
EPS = 1e-4


def reachable_interval(proc: Schlogl, n_starts: int = 30) -> tuple[float, float, list, list]:
    """Range of sigma_lo/sigma_hi over the family, generator held fixed."""
    def ratio(shares):
        net = SchloglCRN(proc, *shares)
        return net.entropy_production(proc.roots[0]) / \
            net.entropy_production(proc.roots[2])

    rng = np.random.default_rng(0)
    out = {}
    for tag, sign in (("min", +1.0), ("max", -1.0)):
        best_val, best_x = np.inf, None
        for _ in range(n_starts):
            x0 = rng.uniform(0.05, 0.95, 4)
            res = minimize(lambda s: sign * ratio(s), x0, method="L-BFGS-B",
                           bounds=[(EPS, 1 - EPS)] * 4)
            if res.fun < best_val:
                best_val, best_x = float(res.fun), res.x.copy()
        out[tag] = (sign * best_val, best_x.tolist())
    return out["min"][0], out["max"][0], out["min"][1], out["max"][1]


def main() -> None:
    print("=" * 78)
    print("1.  the closed forms, against the exact chain")
    print("=" * 78)
    print(f"  {'saddle':>7} {'roots':>28} {'depth diff':>11} {'exact chain':>12}"
          f" {'closed form':>12} {'rel. diff':>10}")
    closed_checks = {}
    for frac in FRACS:
        p = maxwell_point(frac)
        rel, extrap, closed = p.check_closed_form()
        closed_checks[frac] = {"relative_difference": rel,
                               "extrapolated": extrap, "closed_form": closed}
        r1, r2, r3 = p.roots
        print(f"  {frac:7.2f} {f'{r1:.3f}, {r2:.4f}, {r3:.4f}':>28}"
              f" {p.depth_difference():11.1e} {extrap:12.6f} {closed:12.6f}"
              f" {rel:10.1e}")
    print("  The chain is solved exactly and extrapolated in 1/V; the closed form")
    print("  never sees a distribution.  The two agree while the barrier is deep")
    print("  enough for the wells to be resolved, and part ways at frac = 0.45,")
    print("  where the wells are a factor 1.96 apart and the Gaussians overlap.")
    print("  Everything below uses the exact chain, so nothing rests on a fit.")
    print()

    print("=" * 78)
    print("2.  what entropy production says, and what is true")
    print("=" * 78)
    print(f"  {'saddle':>7} {'r3/r1':>8} {'P_lo/P_hi':>10} {'sigma_lo':>11}"
          f" {'sigma_hi':>12} {'ratio':>9}  {'MaxEPP':>6} {'truth':>6}  verdict")
    rows, wrong = [], 0
    for frac in FRACS:
        p = maxwell_point(frac)
        net = SchloglCRN(p)                      # the symmetric member
        s_lo = net.entropy_production(p.roots[0])
        s_hi = net.entropy_production(p.roots[2])
        # The verdict is taken from the exact chain, not from the closed form,
        # so that it does not depend on the asymptotics being accurate.
        occ = closed_checks[frac]["extrapolated"]
        pick = "low" if s_lo > s_hi else "high"
        truth = "low" if occ > 1 else "high"
        ok = "WRONG" if pick != truth else "agrees"
        wrong += ok == "WRONG"
        print(f"  {frac:7.2f} {p.roots[2] / p.roots[0]:8.3f} {occ:10.4f}"
              f" {s_lo:11.4f} {s_hi:12.4f} {s_lo / s_hi:9.5f}"
              f"  {pick:>6} {truth:>6}  {ok}")
        rows.append({"frac": frac, "roots": list(p.roots),
                     "occupation_ratio_exact": occ,
                     "occupation_ratio_closed_form": p.occupation_ratio(),
                     "sigma_lo": s_lo, "sigma_hi": s_hi,
                     "sigma_ratio": s_lo / s_hi, "maxepp_picks": pick,
                     "actually_occupied": truth, "verdict": ok})
    print(f"\n  entropy production names the wrong attractor at {wrong} of"
          f" {len(rows)} Maxwell points.")
    print("  At every one of them the exponential order is silent by construction,")
    print("  so this is not the quasipotential overruling the criterion; it is the")
    print("  criterion being wrong where it is the only thing left to be right.")
    print()

    print("=" * 78)
    print("3.  and sigma is not a function of the process")
    print("=" * 78)
    proc = maxwell_point(0.30)
    ref = SchloglCRN(proc)
    cs = np.linspace(0.5, 1.5, 41) * proc.roots[2]
    wp_ref, wm_ref = proc.birth_death(cs)
    lo, hi, x_lo, x_hi = reachable_interval(proc)
    worst_ldb = worst_rate = 0.0
    for shares in (x_lo, x_hi, [0.5] * 4):
        net = SchloglCRN(proc, *shares)
        worst_ldb = max(worst_ldb, net.check_local_detailed_balance())
        wp, wm = net.process.birth_death(cs)
        worst_rate = max(worst_rate, float(np.abs(wp - wp_ref).max()),
                         float(np.abs(wm - wm_ref).max()))
    print(f"  local detailed balance holds to {worst_ldb:.1e} for every member")
    print(f"  projected rates identical to    {worst_rate:.1e}")
    print(f"  symmetric member                sigma_lo/sigma_hi = "
          f"{ref.entropy_production(proc.roots[0]) / ref.entropy_production(proc.roots[2]):.5f}")
    print(f"  reachable interval              [{lo:.5f}, {hi:.5f}]")
    print(f"  contains unity?                 {'yes' if lo < 1.0 < hi else 'no'}")
    print("  The interval stays below one because both wells sit on the same side")
    print("  of every class's equilibrium: with S3/S2 < r1 and S1 > r3, no channel")
    print("  can be near equilibrium at the high well and far from it at the low.")

    # A profile of one representative member, for the figure: the quasipotential
    # with its two exactly level minima, and the exact stationary law that sits
    # on it.  Stored rather than recomputed at plotting time.
    show = maxwell_point(0.30)
    r1, r2, r3 = show.roots
    grid = np.geomspace(0.55 * r1, 1.35 * r3, 400)
    integrand = show.log_rate_ratio(grid)
    quasi = -np.concatenate([[0.0], np.cumsum(
        0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid))])
    quasi -= np.interp(r1, grid, quasi)
    V_show = 400.0
    n, pi = show.stationary_law(V_show)
    keep = (n / V_show >= grid[0]) & (n / V_show <= grid[-1])
    net_show = SchloglCRN(show)
    profile = {
        "frac": 0.30, "roots": list(show.roots), "V": V_show,
        "c": grid.tolist(), "quasipotential": quasi.tolist(),
        "pi_c": (n[keep] / V_show).tolist(), "pi": pi[keep].tolist(),
        "sigma_lo": net_show.entropy_production(r1),
        "sigma_hi": net_show.entropy_production(r3),
        "occupation_ratio": closed_checks[0.30]["extrapolated"],
    }

    out = {"closed_form_check": {str(k): v for k, v in closed_checks.items()},
           "profile": profile,
           "maxwell_points": rows,
           "wrong_count": wrong,
           "gauge": {"ldb_violation": worst_ldb, "rate_difference": worst_rate,
                     "ratio_interval": [lo, hi],
                     "contains_unity": bool(lo < 1.0 < hi),
                     "shares_min": x_lo, "shares_max": x_hi}}
    path = RESULTS / "schlogl_gauge.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
