"""Measure the occupation ratio of the two basins, and check its decomposition.

The Letter previously quoted the ratio of point values of pi at the two wells and
called it an occupation asymmetry.  It is not: an occupation ratio is a ratio of
basin masses, and that carries the Gaussian volume of each well on top of the peak
height.  This script measures both from the same exact stationary law at every
volume, so that

    d_basin(V)  =  d_point(V) + (1/2) log( det Sigma_lo / det Sigma_hi ) + O(1/V)

is verified rather than assumed, and so that the occupation ratio itself can be
fitted in V and quoted.

Both terms on the right are separately meaningful.  The volume factor follows from
the rates alone, through the Lyapunov equation at each well, and is local.  The
point-value term is the WKB amplitude, a path integral along the instanton, and is
not local.  On these networks the local term is the larger and has the opposite
sign, which is exactly why the two must not be confused.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from toggle import Toggle  # noqa: E402
from toggle_basin import fit_in_V, measure, separatrix_mass  # noqa: E402
from toggle_lattice import Seed  # noqa: E402

RESULTS = ROOT / "results"

NETWORKS = {
    "beta2_gamma3": {
        "params": dict(a1=1.960931, a2=2.0, beta=2.0, gamma=3.0),
        "Vs": [110.0, 140.0, 170.0, 210.0, 260.0, 300.0, 340.0],
    },
    "beta15_gamma4": {
        "params": dict(a1=2.0237879, a2=2.2, beta=1.5, gamma=4.0),
        "Vs": [90.0, 110.0, 130.0, 160.0, 190.0, 230.0, 270.0],
    },
}


def run(name: str, spec: dict) -> dict:
    p = spec["params"]
    tog = Toggle(p["a1"], p["a2"], p["beta"], p["gamma"])
    lo, saddle, hi = tog.classify()
    gauss = tog.gaussian_log_ratio(lo, hi)

    print(f"=== {name} ===")
    print(f"  a1={p['a1']}, a2={p['a2']}, beta={p['beta']}, gamma={p['gamma']}")
    print(f"  wells  ({lo[0]:.4f},{lo[1]:.4f})  and  ({hi[0]:.4f},{hi[1]:.4f})")
    print(f"  local Gaussian log volume ratio  (1/2)log(detS_lo/detS_hi) = {gauss:+.6f}")
    print("     this follows from the rates alone: Lyapunov equation at each well")
    print()
    print("       V | states | nonpos |   d_point |   d_basin | d_basin-d_point"
          " |   mass_lo |  stranded")

    rows = []
    seed = Seed(tog)
    for V in spec["Vs"]:
        r = measure(tog, V, seed)
        rows.append(r)
        print(f"  {V:6.0f} | {r['n_states']:6d} | {r['n_nonpositive']:6d} | "
              f"{r['d_point']:+9.6f} | {r['d_basin']:+9.6f} | "
              f"{r['d_basin'] - r['d_point']:+15.6f} | {r['mass_lo']:9.6f} | "
              f"{r['stranded_fraction']:9.2e}")

    Vs = [r["V"] for r in rows]
    fits = {}
    for key in ("d_point", "d_basin"):
        vals = [r[key] for r in rows]
        fits[key] = {"three": fit_in_V(Vs, vals, 3), "four": fit_in_V(Vs, vals, 4)}

    print()
    print("  fits of d(V) = -V g + k + m/V  (and with a 1/V^2 column added)")
    print("   quantity  terms |            g +- err |            k +- err |"
          "  resid rms |     cond")
    for key in ("d_point", "d_basin"):
        for tag in ("three", "four"):
            f = fits[key][tag]
            print(f"   {key:8s} {f['n_terms']:5d} | {f['g']:+11.3e} {f['g_err']:.1e} | "
                  f"{f['k']:+11.6f} {f['k_err']:.1e} | {f['resid_rms']:10.2e} | "
                  f"{f['cond']:8.1e}")

    k_point = fits["d_point"]["three"]["k"]
    k_basin = fits["d_basin"]["three"]["k"]
    print()
    print("  decomposition check, on the V-independent parts:")
    print(f"    k(point) + Gaussian = {k_point:+.6f} {gauss:+.6f} = {k_point + gauss:+.6f}")
    print(f"    k(basin)            = {k_basin:+.6f}")
    print(f"    difference          = {k_basin - k_point - gauss:+.2e}")
    print()
    print(f"  occupation ratio  P_lo/P_hi = {np.exp(k_basin):.4f}"
          f"   ({100 * (np.exp(k_basin) - 1):+.1f}% from the coin flip)")
    print(f"  of which the local Gaussian factor alone would give "
          f"{np.exp(gauss):.4f} and the amplitude alone {np.exp(k_point):.4f}")

    sep = separatrix_mass(tog, spec["Vs"][len(spec["Vs"]) // 2], seed)
    print(f"  mass within 0.15 of the saddle (assignment ambiguity): {sep:.2e}")
    print()

    return {"params": p, "gaussian_log_ratio": gauss, "rows": rows,
            "fits": fits, "separatrix_mass": sep,
            "occupation_ratio": float(np.exp(k_basin))}


def main() -> None:
    out = {name: run(name, spec) for name, spec in NETWORKS.items()}
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "basins.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
