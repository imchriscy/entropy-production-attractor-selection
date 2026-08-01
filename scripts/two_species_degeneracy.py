"""Tune one rate constant until the two wells are exactly equally deep.

Why bother.  Away from degeneracy the occupation ratio drifts with V, because the
depth difference enters as -V g and swamps everything else; a criterion is then
being tested against the exponential rather than against what the exponential
leaves behind.  At degeneracy the V-linear term vanishes, every volume returns
the same number, and the number is the prefactor.  That is the configuration in
which "sigma names either well while the occupation does not move" says the most.

The knob.  Screening all twelve constants for their effect on the depth
difference (at 3 percent, on two small lattices) picks out the forward constant
of the Y autocatalysis, dg/dlog k = -0.40, which crosses zero within 3 percent.
The plain supply of X, the obvious guess, turns out to be forty times weaker and
leaves the bistable region before it gets anywhere.  Any positive value of the
chosen constant is an equally legitimate network, so tuning it costs the argument
nothing.

The measurement.  log(P_lo/P_hi) = -V g + k + O(1/V), so two volumes give g, and
g is driven to zero by bisection.  Three volumes at the end confirm the result is
flat in V rather than merely small at the volumes used to find it.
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
sys.path.insert(0, str(ROOT / "scripts"))

from two_species_crn import SWITCH_WELLS, TwoSpeciesCRN  # noqa: E402
from two_species_occupation import solve  # noqa: E402

KNOB = 3                     # index of the A' + 2Y <=> 3Y reaction
FIT_VS = (90.0, 140.0)
CHECK_VS = (90.0, 140.0, 200.0)


def with_knob(kf: float) -> TwoSpeciesCRN:
    base = TwoSpeciesCRN()
    rs = list(base.reactions)
    rs[KNOB] = replace(rs[KNOB], kf=kf)
    return TwoSpeciesCRN(tuple(rs))


def depth_difference(kf: float, Vs=FIT_VS) -> tuple[float, float, list]:
    """Fit log(P_lo/P_hi) = -V g + k and return (g, k, rows).

    Returns nan when the constant has taken the network out of the bistable
    region, which happens within a few percent: a shallow saddle is a saddle
    close to a fold, and that is the price of a barrier a lattice can resolve.
    """
    crn = with_knob(kf)
    try:
        lo, saddle, hi = crn.wells_and_saddle(grid=np.linspace(0.1, 2.6, 9))
    except ValueError:
        return float("nan"), float("nan"), []
    rows = [solve(crn, V, (lo, hi))[0] for V in Vs]
    y = np.array([r["log_basin_ratio"] for r in rows])
    V = np.array([r["V"] for r in rows], float)
    A = np.stack([-V, np.ones_like(V)], axis=1)
    (g, k), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(g), float(k), rows


def main() -> None:
    kf0 = TwoSpeciesCRN().reactions[KNOB].kf
    g0, k0, _ = depth_difference(kf0)
    print(f"starting constant {kf0:.8f}: g = {g0:+.6e}, intercept {k0:+.6f}")

    # A larger supply of X deepens the high-x well, so g falls as the constant
    # is reduced.  Step down in small multiplicative steps: the bistable window
    # in this knob is only a few percent wide.
    lo_k, hi_k = kf0, None
    k = kf0
    for _ in range(30):
        k *= 1.005
        g = depth_difference(k)[0]
        print(f"  kf = {k:.8f}  ->  g = {g:+.4e}"
              + ("" if np.isfinite(g) else "   (left the bistable region)"))
        if not np.isfinite(g):
            print("the degeneracy is outside the bistable window of this knob")
            return
        if g * g0 < 0:
            hi_k = k
            break
        lo_k = k
    if hi_k is None:
        print("no sign change found within the window scanned")
        return

    kf_star = brentq(lambda k: depth_difference(k)[0], lo_k, hi_k,
                     xtol=1e-10, rtol=1e-9)
    g_star, k_star, _ = depth_difference(kf_star)
    print(f"\ndegenerate at {kf_star:.10f}: g = {g_star:+.3e}, intercept {k_star:+.6f}")

    crn = with_knob(kf_star)
    lo, saddle, hi = crn.wells_and_saddle(grid=np.linspace(0.1, 2.6, 9))
    print(f"  wells {np.round(lo, 6)} and {np.round(hi, 6)}, saddle {np.round(saddle, 6)}")
    print(f"  local detailed balance holds to {crn.check_local_detailed_balance():.2e}")
    print("\n  every volume should now return the same occupation:")
    rows = []
    for V in CHECK_VS:
        row = solve(crn, V, (lo, hi))[0]
        rows.append(row)
        print(f"    V={V:5.0f}  log basin ratio {row['log_basin_ratio']:+.6f}"
              f"   log peak ratio {row['log_peak_ratio']:+.6f}"
              f"   edge mass {row['boundary_mass']:.1e}")

    spread = max(r["log_basin_ratio"] for r in rows) \
        - min(r["log_basin_ratio"] for r in rows)
    print(f"  spread over the three volumes: {spread:.2e}")

    out = {"knob_index": KNOB, "kf_star": kf_star, "g_star": g_star,
           "intercept": k_star, "spread": spread,
           "wells": [lo.tolist(), saddle.tolist(), hi.tolist()],
           "ldb": crn.check_local_detailed_balance(), "rows": rows}
    path = ROOT / "results" / "two_species_degeneracy.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
