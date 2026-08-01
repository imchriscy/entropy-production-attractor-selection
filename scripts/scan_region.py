"""How the quasipotential fit depends on which region it is asked to fit.

Fitting one polynomial over an entire basin spends its degrees of freedom on the far
tail, where I is large and nothing that matters happens, and pays for it exactly where
the instanton runs.  Over the whole basin the two branches gave barriers 0.0498 and
0.0563 for a quantity that has to be equal, and switching on the saddle constraints
wrecked the Hamilton-Jacobi residual outright (1.6e-2 against 6.9e-4).

The region tried here is a level set of the *local quadratic* of I at the well,
q(c) = (c - x*)' Z (c - x*) / 2, which needs no prior solve: Z comes from the invariant
Lagrangian subspace.  Note that q(S) is about four times the true barrier, so a cut at
depth one is already a tight collar around the well-to-saddle direction rather than
the whole basin.

The number to watch is not the residual on its own -- a fit on fewer points can always
lower it -- but the disagreement between the two branches' barriers, which is zero by
construction at the Maxwell point and so is a genuine out-of-sample test.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from instanton import JumpHamiltonian, hessian_at_fixed_point
from toggle import JUMPS_2D, Toggle
from toggle_hj import collocation_points, solve_hj_branch


def quadratic_cut(ham, pts, well, saddle, depth):
    Z = hessian_at_fixed_point(ham, well)
    d = saddle - well
    q_saddle = 0.5 * d @ Z @ d
    dd = pts - well
    q = 0.5 * np.einsum("ni,ij,nj->n", dd, Z, dd)
    return pts[q <= depth * q_saddle]


def main():
    tog = Toggle(1.960931, 2.0, 2.0, 3.0)
    lo, saddle, hi = tog.classify()
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())

    rows = []
    combos = list(itertools.product((0.7, 1.0, 1.4), (6, 7, 8), (True, False)))
    for depth, degree, pin in combos:
        rec = {"depth": depth, "degree": degree, "pin_saddle": pin}
        t0 = time.time()
        ok = True
        for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
            pts = quadratic_cut(ham, collocation_points(tog, well, saddle, other, n=34),
                                well, saddle, depth)
            try:
                field, coef, info = solve_hj_branch(tog, well, saddle, other,
                                                    degree=degree, pin_saddle=pin,
                                                    pts=pts)
            except Exception as exc:
                rec[tag] = {"error": str(exc)}
                ok = False
                continue
            rec[tag] = {
                "n_points": info["n_points"],
                "hj_rms": info["hj_rms"],
                "hj_rms_relative": info["hj_rms_relative"],
                "barrier": float(field.value(coef, saddle[None, :])[0]),
                "hess_err_at_saddle": info["hess_err_at_saddle"],
            }
        if ok:
            rec["barrier_gap"] = rec["lo"]["barrier"] - rec["hi"]["barrier"]
        rec["seconds"] = round(time.time() - t0, 1)
        rows.append(rec)
        gap = rec.get("barrier_gap")
        print(f"depth {depth}  degree {degree}  pin {int(pin)}  "
              f"npts {rec['lo'].get('n_points')}  "
              f"barriers {rec['lo'].get('barrier', float('nan')):.6f} / "
              f"{rec['hi'].get('barrier', float('nan')):.6f}  "
              f"gap {gap:+.2e}  " if gap is not None else "",
              f"hjrel {rec['lo'].get('hj_rms_relative', float('nan')):.1e} / "
              f"{rec['hi'].get('hj_rms_relative', float('nan')):.1e}  "
              f"hessS {rec['lo'].get('hess_err_at_saddle', float('nan')):.1e} / "
              f"{rec['hi'].get('hess_err_at_saddle', float('nan')):.1e}  "
              f"[{rec['seconds']}s]", flush=True)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "scan_region.json").write_text(
        json.dumps(rows, indent=2, default=float))
    print("written:", ROOT / "results" / "scan_region.json")


if __name__ == "__main__":
    main()
