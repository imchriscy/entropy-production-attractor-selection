"""The reachable interval of sigma_lo/sigma_hi on the degenerate two-species network.

This is the argument of the paper in one number.  The network of
`src/two_species_crn.py`, tuned by `two_species_degeneracy.py` so that its two
wells are exactly equally deep, is divided among chemostatted fuels in ways that
leave the four jump rates -- hence the generator, hence the stationary law at
every volume -- untouched.  The entropy production at the two wells is not
untouched, and the interval it sweeps contains unity, so a rule reading "the
attractor with the larger entropy production is the occupied one" names either
well depending on a bookkeeping choice the process cannot see.

Loading the asymmetry onto the X reactions makes the extra dissipation a function
of x, onto the Y reactions a function of y.  The wells are ordered oppositely in
the two coordinates, which is why the two choices rank them oppositely; that is
the whole mechanism, and the one-species case cannot supply it.

What is reported: the two extremes, the member sitting exactly on unity, the cost
in k_B T of each, and the invariance checks that make the comparison mean
anything.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from two_species_crn import TwoSpeciesCRN, loaded_on  # noqa: E402

#: How far to push the split.  psi -> 0 is unbounded dissipation by
#: Eq. (sigma-split), so the extremes are quoted at a definite, modest cost
#: rather than as a limit.
PSI_EXTREME = 1e-5
PSI_SCAN = (0.4, 0.2, 0.05, 0.02, 5e-3, 1e-3, 1e-4, PSI_EXTREME)


def degenerate_network() -> tuple[TwoSpeciesCRN, list[np.ndarray], dict]:
    """The tuned member and its wells, from the stored degeneracy sweep."""
    d = json.loads((ROOT / "results" / "two_species_degeneracy.json").read_text())
    rs = list(TwoSpeciesCRN().reactions)
    rs[d["knob_index"]] = replace(rs[d["knob_index"]], kf=d["kf_star"])
    return TwoSpeciesCRN(tuple(rs)), [np.array(w) for w in d["wells"]], d


def member(crn, wells, species: str, psi: float) -> dict:
    """One split: its sigma at both wells, its cost, and its invariance checks."""
    lo, _, hi = wells
    net = loaded_on(crn, species, psi=psi)
    s_lo, s_hi = net.entropy_production(lo), net.entropy_production(hi)
    return {"species": species, "psi": psi,
            "sigma_lo": s_lo, "sigma_hi": s_hi, "ratio": s_lo / s_hi,
            "cost_kT": max(abs(a) for a in net.cycle_affinities().values()),
            "rate_gap": net.totals_differ_from(crn),
            "ldb": net.check_local_detailed_balance()}


def main() -> None:
    crn, wells, deg = degenerate_network()
    lo, saddle, hi = wells
    occupation = float(np.exp(deg["intercept"]))

    print(f"degenerate network: g = {deg['g_star']:+.2e},"
          f" P_lo/P_hi = {occupation:.4f}"
          f" (spread over V {deg['spread']:.1e})")
    print(f"  wells {np.round(lo, 6)} and {np.round(hi, 6)}")
    print(f"  local detailed balance {crn.check_local_detailed_balance():.2e}\n")

    print(f"{'species':>8} {'psi':>9} {'sigma_lo':>10} {'sigma_hi':>10}"
          f" {'ratio':>8} {'cost/kT':>8} {'rate gap':>10}")
    rows = []
    for species in ("x", "y"):
        for psi in PSI_SCAN:
            r = member(crn, wells, species, psi)
            rows.append(r)
            print(f"{species:>8} {psi:9.0e} {r['sigma_lo']:10.4f}"
                  f" {r['sigma_hi']:10.4f} {r['ratio']:8.3f}"
                  f" {r['cost_kT']:8.2f} {r['rate_gap']:10.1e}")
        print()

    low = member(crn, wells, "x", PSI_EXTREME)
    high = member(crn, wells, "y", PSI_EXTREME)
    interval = [low["ratio"], high["ratio"]]
    straddles = interval[0] < 1.0 < interval[1]

    # The member that sits exactly on unity: the point at which the criterion
    # has no opinion at all while the occupation is still 4.45 to one.
    f = lambda lp: member(crn, wells, "x", 10.0 ** lp)["ratio"] - 1.0  # noqa: E731
    lp = brentq(f, np.log10(PSI_EXTREME), np.log10(0.4), xtol=1e-12)
    unity = member(crn, wells, "x", 10.0 ** lp)

    print(f"reachable interval of sigma_lo/sigma_hi: "
          f"[{interval[0]:.3f}, {interval[1]:.3f}]"
          f"   straddles unity: {straddles}")
    print(f"  extremes cost {low['cost_kT']:.2f} and {high['cost_kT']:.2f} kT")
    print(f"  unity reached at psi = {unity['psi']:.4e},"
          f" cost {unity['cost_kT']:.2f} kT, ratio {unity['ratio']:.8f}")
    print(f"  worst rate disagreement over the whole family:"
          f" {max(r['rate_gap'] for r in rows):.1e}")
    print(f"  worst local detailed balance violation:"
          f" {max(r['ldb'] for r in rows):.1e}")
    print(f"\n  and the truth, identical on every member: "
          f"P_lo/P_hi = {occupation:.4f}")

    out = {"occupation_ratio": occupation,
           "log_occupation_ratio": deg["intercept"],
           "occupation_spread_over_V": deg["spread"],
           "g_star": deg["g_star"],
           "wells": [lo.tolist(), saddle.tolist(), hi.tolist()],
           "interval": interval,
           "straddles_unity": bool(straddles),
           "cost_at_extremes_kT": [low["cost_kT"], high["cost_kT"]],
           "unity": unity,
           "worst_rate_gap": max(r["rate_gap"] for r in rows),
           "worst_ldb": max(r["ldb"] for r in rows),
           "rows": rows}
    path = ROOT / "results" / "two_species_gauge.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
