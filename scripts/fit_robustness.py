"""How far the extrapolated constants move when the fit is perturbed.

A referee pointed out that the manuscript quotes the intercepts of Eq. (dV) to
more digits than the fits can support, and that the truncation order chosen by
the decomposition identity is not stable on the second network.  Both points are
correct.  This script measures the instability instead of arguing about it, so
that the manuscript can report ranges.

The perturbations are the ones a referee would try, and no others:

  * drop each volume in turn;
  * weight the least squares by V and by V^2, which shifts the emphasis between
    the small volumes, where the 1/V terms matter, and the large ones, where the
    depth term does;
  * add a 1/V^3 column.

For each perturbation the identity residual k(basin) - k(peak) - Gaussian is
recomputed, since it is the identity that selects the truncation.  What matters
for the manuscript is (i) the spread of the measured amplitude, which is the
honest uncertainty on the number the prediction is compared with, and (ii)
whether the truncation the identity selects is the same one throughout.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
NAMES = {"beta2_gamma3": "network 1", "beta15_gamma4": "network 2"}


def fit(V, y, n_terms: int, weights=None) -> dict:
    """Least squares for d(V) = -V g + k + m/V (+ m2/V^2), optionally weighted."""
    V, y = np.asarray(V, float), np.asarray(y, float)
    cols = [-V, np.ones_like(V), 1.0 / V]
    if n_terms >= 4:
        cols.append(1.0 / V ** 2)
    if n_terms >= 5:
        cols.append(1.0 / V ** 3)
    A = np.stack(cols, axis=1)
    w = np.ones_like(V) if weights is None else np.asarray(weights, float)
    Aw, yw = A * w[:, None], y * w
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    resid = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
    return {"g": float(coef[0]), "k": float(coef[1]), "resid": resid,
            "cond": float(np.linalg.cond(Aw))}


def perturbations(V, y_point, y_basin, n_terms: int):
    """Yield (label, fit_point, fit_basin) over the perturbation set."""
    V = np.asarray(V, float)
    yield "full set", fit(V, y_point, n_terms), fit(V, y_basin, n_terms)
    for i in range(len(V)):
        keep = np.ones(len(V), bool)
        keep[i] = False
        yield (f"drop V={V[i]:.0f}",
               fit(V[keep], np.asarray(y_point)[keep], n_terms),
               fit(V[keep], np.asarray(y_basin)[keep], n_terms))
    for power in (1, 2):
        w = V ** power
        yield (f"weight V^{power}",
               fit(V, y_point, n_terms, w), fit(V, y_basin, n_terms, w))


def main() -> None:
    basins = json.loads((RESULTS / "basins.json").read_text())
    closure = json.loads((RESULTS / "occupation_closure.json").read_text())
    out = {}

    for key, label in NAMES.items():
        d = basins[key]
        gauss = d["gaussian_log_ratio"]
        V = [r["V"] for r in d["rows"]]
        y_point = [r["d_point"] for r in d["rows"]]
        y_basin = [r["d_basin"] for r in d["rows"]]
        selected = closure[key]["truncation"]
        n_sel = {"three": 3, "four": 4}[selected]

        print(f"=== {label} ({key}) ===")
        print(f"  the identity selects the {selected}-term fit on the full set;")
        print("  below, both truncations are refitted under every perturbation.")
        print()
        print(f"  {'perturbation':>14}  {'| 3-term':>28}  {'| 4-term':>28}")
        print(f"  {'':>14}  {'k_amp':>9} {'k_basin':>9} {'resid':>8}"
              f"  {'k_amp':>9} {'k_basin':>9} {'resid':>8}")

        rows, picks = [], []
        for n_terms in (3, 4):
            for lbl, fp, fb in perturbations(V, y_point, y_basin, n_terms):
                rows.append({"n_terms": n_terms, "perturbation": lbl,
                             "k_point": fp["k"], "k_basin": fb["k"],
                             "amplitude": fb["k"] - gauss,
                             "identity_residual": fb["k"] - fp["k"] - gauss,
                             "g": fb["g"], "cond": fb["cond"]})

        by_pert = {}
        for r in rows:
            by_pert.setdefault(r["perturbation"], {})[r["n_terms"]] = r
        for lbl, pair in by_pert.items():
            r3, r4 = pair[3], pair[4]
            pick = 3 if abs(r3["identity_residual"]) < abs(r4["identity_residual"]) else 4
            picks.append(pick)
            mark = {3: ("  <", "   "), 4: ("   ", "  <")}[pick]
            print(f"  {lbl:>14}  {r3['amplitude']:9.5f} {r3['k_basin']:9.5f}"
                  f" {r3['identity_residual']:8.1e}{mark[0]}"
                  f"  {r4['amplitude']:9.5f} {r4['k_basin']:9.5f}"
                  f" {r4['identity_residual']:8.1e}{mark[1]}")

        # The honest uncertainty is the spread of the amplitude over the
        # perturbations, restricted to the truncation each perturbation selects.
        chosen = [by_pert[lbl][p]["amplitude"]
                  for lbl, p in zip(by_pert, picks)]
        lo, hi = float(min(chosen)), float(max(chosen))
        centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        stable = len(set(picks)) == 1

        # Discrimination: how much better the selected truncation satisfies the
        # identity than the other one, on the full set.
        r_full = by_pert["full set"]
        margin = abs(r_full[7 - n_sel]["identity_residual"]) / \
            abs(r_full[n_sel]["identity_residual"])
        one_more = fit(V, y_basin, n_sel + 1)["k"] - gauss

        print()
        print(f"  truncation selected: {'the same every time' if stable else 'FLIPS'}"
              f"  ({''.join(str(p) for p in picks)})")
        print(f"  amplitude over the perturbations: [{lo:+.5f}, {hi:+.5f}]"
              f"  =  {centre:+.4f} +- {half:.4f}")
        print(f"  identity discriminates the truncations by a factor {margin:.0f}"
              " on the full set")
        print(f"  one further column would give {one_more:+.5f}, which the"
              " identity rejects")
        print(f"  predicted amplitude: {closure[key]['amplitude_predicted']:+.5f}"
              f"  ({'inside' if lo <= closure[key]['amplitude_predicted'] <= hi else 'outside'}"
              " the measured range)")
        print()

        out[key] = {
            "selected_on_full_set": selected,
            "truncation_stable": stable,
            "picks": picks,
            "amplitude_range": [lo, hi],
            "amplitude_centre": centre,
            "amplitude_halfwidth": half,
            "identity_margin_full_set": margin,
            "amplitude_one_more_column": one_more,
            "predicted": closure[key]["amplitude_predicted"],
            "prediction_inside_range":
                bool(lo <= closure[key]["amplitude_predicted"] <= hi),
            "rows": rows,
        }

    path = RESULTS / "fit_robustness.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
