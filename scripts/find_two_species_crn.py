"""Search for a reaction list meeting all the conditions the argument needs at once.

The conditions.  Three positive fixed points with the outer two stable; the two
wells ordered oppositely in x and y, so that loading the thermodynamic asymmetry
onto one species or the other ranks them oppositely; a drift Jacobian that is not
symmetric, so the network is genuinely non-gradient; and, the point of the
exercise, an achievable interval of sigma_lo/sigma_hi that straddles unity while
the generator is untouched.

The family searched.  Both species are Schlogl-like and repress each other by
accelerating the other's removal, which is an ordinary bimolecular reaction and
needs no promoter:

    A  + 2X <=> 3X        A' + 2Y <=> 3Y
    B  <=> X              B' <=> Y
    C  + Y  <=> X + Y     C' + X  <=> Y + X

The last pair is the coupling: read left to right it produces, read right to left
it removes, and the removal term is proportional to xy.  Making the two species'
Schlogl constants unequal removes any swap symmetry, so nothing about the two
wells agrees for a trivial reason.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from two_species_crn import Reaction, TwoSpeciesCRN, loaded_on  # noqa: E402


def build(rx, ry, coupling, leak=0.02) -> TwoSpeciesCRN:
    """rx, ry are (r1, r2, r3) Schlogl root triples; coupling is (lambda_x, lambda_y)."""
    lx, ly = coupling
    out = []
    for (r1, r2, r3), s in ((rx, "x"), (ry, "y")):
        S1, S2, S3 = r1 + r2 + r3, r1 * r2 + r1 * r3 + r2 * r3, r1 * r2 * r3
        out.append(Reaction(kf=S1, kb=1.0, species=s, p=2 if s == "x" else 0,
                            q=0 if s == "x" else 2))
        out.append(Reaction(kf=S3, kb=S2, species=s))
    out.append(Reaction(kf=leak, kb=lx, species="x", q=1))
    out.append(Reaction(kf=leak, kb=ly, species="y", p=1))
    return TwoSpeciesCRN(tuple(out))


def crossing_cost(crn: TwoSpeciesCRN, lo, hi) -> dict:
    """How much driving it takes to move sigma's verdict from one well to the other.

    Splitting can only raise sigma, so the reachable values are
    sigma_s = B_s + Rx_s Ax + Ry_s Ay with Ax, Ay >= 0 the asymmetry per unit
    one-way rate on each species and B the baseline of the unsplit network.  The
    ratio therefore starts at B_lo/B_hi and tends to Rx_lo/Rx_hi or Ry_lo/Ry_hi
    as the driving on one species is taken large.  If unity lies between the
    baseline and one of those limits, the crossing happens at a finite

        A* = (B_lo - B_hi) / (R_hi - R_lo),

    which is the quantity to minimise: it is an affinity, in units of kT per
    turnover, and it has to be one a cell could actually pay.
    """
    B_lo, B_hi = crn.entropy_production(lo), crn.entropy_production(hi)
    wxp_lo, _, wyp_lo, _ = crn.totals(lo[0], lo[1])
    wxp_hi, _, wyp_hi, _ = crn.totals(hi[0], hi[1])
    R = {"x": (float(wxp_lo), float(wxp_hi)), "y": (float(wyp_lo), float(wyp_hi))}
    out = {"baseline_ratio": B_lo / B_hi, "limits": {}, "A_star": {}}
    for s, (r_lo, r_hi) in R.items():
        out["limits"][s] = r_lo / r_hi
        denom = r_hi - r_lo
        gap = B_lo - B_hi
        a = gap / denom if denom != 0.0 else np.inf
        out["A_star"][s] = float(a) if a > 0 else np.inf
    best = min(out["A_star"].values())
    out["A_star_best"] = float(best)
    return out


def evaluate(crn: TwoSpeciesCRN) -> dict | None:
    try:
        lo, saddle, hi = crn.wells_and_saddle()
    except ValueError:
        return None
    if not (lo[1] > hi[1]):                       # y must run against x
        return None
    if hi[0] / lo[0] < 1.3 or lo[1] / hi[1] < 1.3:  # both must actually move
        return None
    vort = [crn.vorticity(c) for c in (lo, hi)]
    if min(abs(v) for v in vort) < 1e-3:
        return None
    cost = crossing_cost(crn, lo, hi)
    if not np.isfinite(cost["A_star_best"]):
        return None
    return {"lo": lo.tolist(), "saddle": saddle.tolist(), "hi": hi.tolist(),
            "vorticity": vort, "ldb": crn.check_local_detailed_balance(), **cost}


def main() -> None:
    roots_x = [(1.0, 2.0, 3.0), (1.0, 1.8, 3.2), (0.8, 2.0, 3.5), (1.0, 2.5, 4.5)]
    roots_y = [(1.0, 2.2, 3.4), (1.2, 2.0, 2.9), (0.9, 1.7, 3.1), (1.0, 2.4, 4.2)]
    couplings = [(0.05, 0.05), (0.10, 0.08), (0.15, 0.10), (0.22, 0.15),
                 (0.30, 0.20), (0.38, 0.26), (0.45, 0.32)]

    hits = []
    for rx, ry, cp in itertools.product(roots_x, roots_y, couplings):
        got = evaluate(build(rx, ry, cp))
        if got is None:
            continue
        got |= {"roots_x": list(rx), "roots_y": list(ry), "coupling": list(cp)}
        hits.append(got)

    hits.sort(key=lambda h: h["A_star_best"])
    print(f"{len(hits)} of {len(roots_x) * len(roots_y) * len(couplings)}"
          f" candidates are bistable with the wells ordered oppositely\n")
    print(f"{'roots x':>18} {'roots y':>18} {'coupling':>14}"
          f" {'baseline':>9} {'lim x':>8} {'lim y':>8} {'A*':>9}")
    for h in hits[:12]:
        print(f"{str(tuple(h['roots_x'])):>18} {str(tuple(h['roots_y'])):>18}"
              f" {str(tuple(h['coupling'])):>14}"
              f" {h['baseline_ratio']:9.3f} {h['limits']['x']:8.3f}"
              f" {h['limits']['y']:8.3f} {h['A_star_best']:9.2f}")
    if hits:
        best = hits[0]
        print("\ncheapest crossing:")
        print(f"  wells {np.round(best['lo'], 4)} and {np.round(best['hi'], 4)}")
        print(f"  baseline sigma ratio {best['baseline_ratio']:.4f},"
              f" limits {best['limits']}")
        print(f"  affinity needed to cross unity: {best['A_star_best']:.2f} kT"
              f"  (one ATP is about 20)")
        print(f"  local detailed balance holds to {best['ldb']:.2e}")
        (ROOT / "results" / "two_species_crn_search.json").write_text(
            json.dumps({"hits": hits, "best": best}, indent=1) + "\n")


if __name__ == "__main__":
    main()
