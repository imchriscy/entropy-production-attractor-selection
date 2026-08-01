"""The amplitude difference from the rates alone, with no probability distribution.

Everything else in the project reads the amplitude off a measured stationary
distribution or off a lattice.  This route touches neither: it takes the four rate
functions, fits the quasipotential well enough to supply instanton *paths*, propagates
the curvature along those paths from exact endpoint data, and integrates the WKB
transport equation.  The number it produces is compared against the lattice only at
the very end.

Two convergence checks stand in for an error bar.  The answer must be flat in the
polynomial degree used for the path, since the path is the only thing that degree
controls, and it must extrapolate cleanly to zero matching radius, since that radius
is where the propagated curvature is handed over to its exact saddle value.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from toggle import Toggle, JUMPS_2D
from instanton import JumpHamiltonian
from amplitude_pde import focused_points, solve_hj_newton_ladder, hybrid_leg
from toggle_hj import PowerWarp

RADII = (0.24, 0.18, 0.14, 0.11, 0.08, 0.06, 0.04)

# Where the basis is built.  A monomial basis converges only inside the domain of
# analyticity of what it represents, and a Hill coefficient of 3/2 puts a branch point
# of a1/(1 + y^{3/2}) at y = 0, which is 0.154 from the second network's upper well and
# seven times closer than the collocation region is wide.  Building the polynomial in
# v = sqrt(y) turns that rate into a1/(1 + v^3), whose nearest singularity is 0.87
# away, and the change of variable is exact: the chain rule is carried through
# PolyField and the two monomial-derivative helpers.  Nothing else about the network,
# the points or the transport equation moves.
WARPS = {"beta15_gamma4": PowerWarp(0.5, axis=1)}

# (a1, a2, beta, gamma), the lattice measurement the prediction must not see, and how
# far the collocation points are kept off the axes.  The second network needs 0.1
# because its Hill coefficient of 3/2 makes the rates non-analytic at y = 0 and its
# well sits at y = 0.154; see `focused_points`.
NETWORKS = {
    "beta2_gamma3": ((1.960931, 2.0, 2.0, 3.0), -0.021983, 0.001356, 0.0),
    "beta15_gamma4": ((2.0237879, 2.2, 1.5, 4.0), -0.085386, 0.007937, 0.10),
}


def run(tog, degree, radii=RADII, n_grid=46, depth=0.7, margin=0.0, warp=None):
    lo, saddle, hi = tog.classify()
    rates = tog.rate_list()
    jumps = np.asarray(JUMPS_2D, float)
    ham = JumpHamiltonian(jumps, rates)

    out = {}
    for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
        pts = focused_points(tog, ham, well, saddle, other, n_grid=n_grid,
                             depth=depth, margin=margin)
        field, coef, info = solve_hj_newton_ladder(tog, well, saddle, other,
                                                   degree=degree, pts=pts,
                                                   pin_saddle=True, w_grad=0.0,
                                                   warp=warp)
        grad_I = lambda c, f=field, k=coef: f.grad(k, c[None, :])[0]
        hess_I = lambda c, f=field, k=coef: f.hess(k, np.atleast_2d(c))[0]
        out[tag] = {
            "barrier": float(field.value(coef, saddle[None, :])[0]),
            "hj": info["hj_rms_relative"],
            "legs": [hybrid_leg(jumps, rates, grad_I, hess_I, saddle, well, r_match=r)
                     for r in radii],
        }
    return out


def plateau(radii, values):
    """The flattest window of three consecutive radii, and its spread.

    A linear extrapolation to r = 0 was the wrong summary once the saddle expansion
    went in.  With the constant-Z0 tail the answer drifted steeply and linearly and
    an extrapolation was all there was; with the linear term the drift collapses into
    a plateau over the middle radii, flanked by the tail's remaining O(r^2) error at
    large r and by the Riccati mode's (L/r)^2 growth at small r.  The flat window is
    the answer, and its width is the honest error bar.
    """
    r = np.asarray(radii, float)
    v = np.asarray(values, float)
    best = None
    for i in range(len(v) - 2):
        window = v[i:i + 3]
        spread = float(window.max() - window.min())
        if best is None or spread < best[1]:
            best = (float(window.mean()), spread, (r[i], r[i + 2]))
    return best


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_warp = "--warp" in sys.argv
    only = args[0] if args else None
    summary = {}
    for name, (params, measured, measured_err, margin) in NETWORKS.items():
        if only and only != name:
            continue
        warp = WARPS.get(name) if use_warp else None
        tog = Toggle(*params)
        print(f"=== {name}   a1={params[0]} a2={params[1]} "
              f"beta={params[2]} gamma={params[3]}"
              + (f"   basis in v = y^{warp.q:g}" if warp is not None else ""))
        print("  degree" + "".join(f"{r:>10.2f}" for r in RADII)
              + f"{'plateau':>12}{'spread':>10}{'over r':>14}")
        values = []
        for degree in (10, 11, 12, 13, 14):
            t0 = time.time()
            out = run(tog, degree, margin=margin, warp=warp)
            diff = [out["hi"]["legs"][i]["d_phi"] - out["lo"]["legs"][i]["d_phi"]
                    for i in range(len(RADII))]
            value, spread, window = plateau(RADII, diff)
            values.append(value)
            print(f"  {degree:6d}" + "".join(f"{d:>10.5f}" for d in diff)
                  + f"{value:>12.5f}{spread:>10.1e}"
                  + f"{f'{window[0]:.2f}-{window[1]:.2f}':>14}"
                  + f"   [{time.time() - t0:.0f}s]", flush=True)
        pred, pred_err = float(np.mean(values)), float(np.std(values))
        sigma = abs(pred - measured) / np.hypot(pred_err, measured_err)
        summary[name] = (pred, pred_err, measured, measured_err, sigma)
        print(f"  predicted {pred:+.5f} +- {pred_err:.5f} from rates alone")
        print(f"  measured  {measured:+.5f} +- {measured_err:.5f} on the lattice")
        print(f"  they differ by {sigma:.2f} sigma")
        print(flush=True)

    print("summary")
    for name, (p, pe, m, me, s) in summary.items():
        print(f"  {name:16s} predicted {p:+.5f} +- {pe:.5f}   "
              f"measured {m:+.5f} +- {me:.5f}   {s:.2f} sigma")


if __name__ == "__main__":
    main()
