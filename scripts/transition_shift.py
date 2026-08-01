"""Where the first-order transition actually sits, and why it is not the Maxwell point.

Endres locates the switch between the low and high states at a critical value of
the driving b.  In the large-volume limit that value is the Maxwell point, where
the two wells are equally deep and the exponential cancels.  But the exponential
cancelling is not the same as the two states being equally occupied: what is left
over is the prefactor ratio, and at the Maxwell point of this model it is not one.

So the true transition, the point where the two basins actually carry equal mass,
is displaced from the Maxwell point.  The displacement is O(1/V) and its
coefficient is fixed in closed form by the prefactor:

    log(P_lo/P_hi) = -V g(eps) + log R,    g(0) = 0,
    hence   eps_c = log R / (V g'(0)) + O(V^-2),

with R the closed-form ratio at the Maxwell point.  This script measures eps_c on
the exact chain at several volumes and checks that V eps_c converges to that
coefficient.  Nothing is fitted: R and g'(0) both come from the rates.

The driving.  In Schlogl's rates w_{+1}=k_{+1}a, w_{-1}=k_{-1}x, w_{+2}=k_{+2}x^3,
w_{-2}=k_{-2}bx^2 the totals are W+ = k_{+1}a + k_{-2}b c^2 and
W- = k_{-1}c + k_{+2}c^3, so the reservoir concentration b is exactly the
coefficient of c^2 in W+.  Scaling that one coefficient is Endres's scan.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from schlogl_crn import Schlogl, maxwell_point  # noqa: E402

RESULTS = ROOT / "results"


def from_totals(F0: float, F2: float, B0: float, B2: float) -> Schlogl:
    """Rebuild the process from its four rate coefficients.

    W+ - W- = -B2 c^3 + F2 c^2 - B0 c + F0, whose roots are the steady states.
    """
    r = np.roots([-B2, F2, -B0, F0])
    if np.max(np.abs(r.imag)) > 1e-9 * max(1.0, np.max(np.abs(r.real))):
        raise ValueError("left the bistable region: complex roots")
    r = np.sort(r.real)
    return Schlogl((float(r[0]), float(r[1]), float(r[2])), k=B2)


def family(base: Schlogl):
    """eps -> the member with b scaled by (1+eps), the other three fixed."""
    t = base.totals

    def member(eps: float) -> Schlogl:
        return from_totals(t["F0"], t["F2"] * (1.0 + eps), t["B0"], t["B2"])

    return member


def analyse(frac: float, Vs) -> dict:
    base = maxwell_point(frac)
    member = family(base)

    # The Maxwell point is eps = 0 by construction; confirm, and get the slope
    # of the depth difference there.
    g0 = base.depth_difference()
    h = 1e-4
    gp = (member(h).depth_difference() - member(-h).depth_difference()) / (2 * h)
    R = base.occupation_ratio()
    coefficient = np.log(R) / gp

    rows = []
    for V in Vs:
        # log(P_lo/P_hi) is decreasing in eps (more b favours the high state),
        # so bracket the root of "ratio = 1" on either side of the Maxwell point.
        def f(eps: float) -> float:
            return np.log(member(eps).exact_occupation_ratio(V))

        span = abs(coefficient) / V
        lo, hi = -2.0 * span - 1e-7, 2.0 * span + 1e-7
        for _ in range(12):
            if f(lo) * f(hi) < 0:
                break
            lo, hi = 2.0 * lo, 2.0 * hi
        else:
            raise ValueError(f"no sign change for V={V} on [{lo:.3g},{hi:.3g}]")
        eps_c = brentq(f, lo, hi, xtol=1e-15, rtol=1e-13)
        rows.append({"V": float(V), "eps_c": float(eps_c),
                     "V_eps_c": float(V * eps_c),
                     "depth_at_transition": float(member(eps_c).depth_difference())})

    # Richardson: V eps_c = coefficient + a/V + ...
    Varr = np.array([r["V"] for r in rows])
    y = np.array([r["V_eps_c"] for r in rows])
    A = np.stack([np.ones_like(Varr), 1.0 / Varr], axis=1)
    fit, *_ = np.linalg.lstsq(A, y, rcond=None)

    return {"frac": frac, "roots": list(base.roots),
            "maxwell_depth_residual": float(g0),
            "g_prime": float(gp), "R_closed": float(R),
            "predicted_coefficient": float(coefficient),
            "extrapolated_coefficient": float(fit[0]),
            "relative_error": float(abs(fit[0] - coefficient) / abs(coefficient)),
            "rows": rows}


def main() -> None:
    Vs = [400.0, 800.0, 1600.0, 3200.0]
    out = []
    for frac in (0.30, 0.35, 0.40):
        d = analyse(frac, Vs)
        out.append(d)
        r1, r2, r3 = d["roots"]
        print(f"=== saddle fraction {frac:.2f}:  wells at {r1:.4f} and {r3:.4f}")
        print(f"  Maxwell point residual in depth   {d['maxwell_depth_residual']:+.2e}")
        print(f"  closed-form prefactor ratio R     {d['R_closed']:.6f}")
        print(f"  dg/deps at the Maxwell point      {d['g_prime']:+.6f}")
        print(f"  predicted V*eps_c = logR/g'       {d['predicted_coefficient']:+.6f}")
        print(f"  {'V':>8} {'eps_c':>14} {'V eps_c':>12} {'depth there':>14}")
        for r in d["rows"]:
            print(f"  {r['V']:8.0f} {r['eps_c']:14.3e} {r['V_eps_c']:12.6f}"
                  f" {r['depth_at_transition']:14.3e}")
        print(f"  extrapolated V*eps_c              {d['extrapolated_coefficient']:+.6f}"
              f"   ({d['relative_error']:.2%} from predicted)")
        print()

    print("Reading of the table: at the Maxwell point the two wells are equally")
    print("deep and the exponential says nothing, yet the low state already holds")
    print("the mass.  Equal occupation is reached only after the driving is pushed")
    print("further, by an amount that vanishes as 1/V with a coefficient the")
    print("prefactor predicts.  At the true transition the depth difference is")
    print("log(R)/V, not zero.")

    path = RESULTS / "transition_shift.json"
    path.write_text(json.dumps({"volumes": Vs, "members": out}, indent=1) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
