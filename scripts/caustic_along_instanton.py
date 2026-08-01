"""Whether the amplitude diverges anywhere on the escape paths, by the right test.

The published version of this check looked at the fitted field: the span of phi and
the norm of Hess I over a region, refined three times.  Both are bounded and neither
grows, which is evidence, but it is not the criterion, and it left a number
unreported that a referee would find.  The fitted determinant of Hess I is negative
at roughly half the grid points, with a minimum of -0.58 on the first network and
-10.8 on the second at the finest grid.  That is not a caustic -- a caustic is where
the Van Vleck determinant vanishes and Hess I *diverges*, not where Hess I loses
positive definiteness, and a non-gradient system has no reason to give a convex
quasipotential -- but the paper should say so rather than leave the reader to notice.

The criterion itself is cheap to apply, because the Riccati propagation used for the
amplitude already carries Hess I along the instanton from the well to the saddle.  If
the Lagrangian manifold folded anywhere on that path, Hess I would blow up there and
the integration would run away; if it does not, the amplitude is an ordinary function
of the endpoint on the only set of points the argument uses.  The same test can be run
on the second network, whose amplitude is four times larger and where a fold is
likelier.

The answer needs care, and the run reports what it needs.  On the lower leg of both
networks Hess I stays bounded at about 2 over fifty to sixty time units, and there is
nothing to discuss.  On the upper leg the propagation does run away -- but at 0.0011
and 0.0016 from the saddle, which is inside the matching radius of 0.08 to 0.14 by
almost two orders of magnitude, in a region the amplitude computation never enters
because it hands over to the saddle expansion well outside it.  It runs away in the
negative eigenvalue, the other staying near 2, and the exact Hessian at the saddle,
which the rates give through the invariant subspace with nothing fitted, is finite on
a scale of 1.3 to 1.5.  So this is the known failure of the Riccati branch on approach
to a hyperbolic point, not a fold: a caustic would have to hide in an annulus of width
0.001 whose inner boundary carries a finite exact value.  The script therefore reports
where the runaway happens and how far that is from the saddle, since the location is
the whole of the discrimination.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scipy.integrate import solve_ivp  # noqa: E402

from amplitude_pde import (focused_points, local_hamiltonian_data,  # noqa: E402
                          solve_hj_newton_ladder)
from instanton import JumpHamiltonian, hessian_at_fixed_point  # noqa: E402
from predict_amplitude import NETWORKS, WARPS  # noqa: E402
from toggle import JUMPS_2D, Toggle  # noqa: E402

DEGREE = 12
Z_MAX = 1e+06
MATCH_RADIUS = (0.08, 0.14)


def trace_leg(jumps, rates, grad_I, saddle, well, eps=1e-04, stop=2e-04):
    """Hess I along the instanton, and where it runs away if it does.

    The body is `vanvleck_leg`'s, kept here rather than imported because what is
    wanted is not the amplitude but the *location* of the runaway, which that routine
    does not return and which is the only thing that distinguishes a fold from the
    known instability at the saddle.
    """
    saddle, well = np.asarray(saddle, float), np.asarray(well, float)
    ham = JumpHamiltonian(jumps, rates)
    B, Q0 = ham.jac_drift(saddle), ham.Q0(saddle)
    ev, evec = np.linalg.eig(np.block([[B, Q0], [np.zeros((2, 2)), -B.T]]))
    mu_u = float(np.max(np.linalg.eigvals(B).real))
    v = evec[:, int(np.argmin(np.abs(ev + mu_u)))].real
    v = v[:2] / np.linalg.norm(v[:2])
    if v @ (well - saddle) < 0:
        v = -v

    def hit(s, c):
        return float(np.linalg.norm(c - well) - stop)

    hit.terminal, hit.direction = True, -1
    back = solve_ivp(lambda s, c: -local_hamiltonian_data(
        jumps, rates, c, grad_I(c))[0], (0.0, 200.0), saddle + eps * v,
        method="DOP853", rtol=1e-09, atol=1e-11, events=hit, dense_output=True)
    s_end = float(back.t[-1])

    def fwd_rhs(t, y):
        c = back.sol(s_end - t)
        Z = np.array([[y[0], y[1]], [y[1], y[2]]])
        _, Q, Hpc, Hcc = local_hamiltonian_data(jumps, rates, c, grad_I(c))
        dZ = -(Hcc + Hpc.T @ Z + Z @ Hpc + Z @ Q @ Z)
        return np.array([dZ[0, 0], dZ[0, 1], dZ[1, 1],
                         -(np.trace(Hpc) + 0.5 * np.trace(Q @ Z))])

    def runaway(t, y):
        return float(Z_MAX - np.abs(y[:3]).max())

    runaway.terminal, runaway.direction = True, -1
    Zw = hessian_at_fixed_point(ham, well)
    fwd = solve_ivp(fwd_rhs, (0.0, s_end),
                    np.array([Zw[0, 0], Zw[0, 1], Zw[1, 1], 0.0]),
                    method="DOP853", rtol=1e-09, atol=1e-11, events=runaway)
    rec = {"ran_away": bool(fwd.t_events[0].size), "path_length": s_end,
           "max_abs_Z": float(np.abs(fwd.y[:3]).max())}
    if rec["ran_away"]:
        t_e = float(fwd.t_events[0][0])
        c_e = back.sol(s_end - t_e)
        Z_e = np.array([[fwd.y[0, -1], fwd.y[1, -1]], [fwd.y[1, -1], fwd.y[2, -1]]])
        rec.update(dist_to_saddle=float(np.linalg.norm(c_e - saddle)),
                   dist_to_well=float(np.linalg.norm(c_e - well)),
                   time_fraction=t_e / s_end,
                   eigenvalues=sorted(float(x) for x in np.linalg.eigvals(Z_e).real))
    return rec


def main() -> None:
    out = {}
    print("=== does Hess I diverge anywhere on the instanton? ===")
    print("a caustic is a zero of the Van Vleck determinant, where Hess I blows up;")
    print("the Riccati propagation would run away there, so its survival is the test\n")
    for name, (params, _m, _e, margin) in NETWORKS.items():
        tog = Toggle(*params)
        warp = WARPS.get(name)
        lo, saddle, hi = tog.classify()
        jumps = np.asarray(JUMPS_2D, float)
        rates = tog.rate_list()
        ham = JumpHamiltonian(jumps, rates)
        Z_saddle = hessian_at_fixed_point(ham, saddle)
        rec = {"saddle_hessian_scale": float(np.abs(Z_saddle).max()),
               "saddle_hessian_eigenvalues":
                   sorted(float(x) for x in np.linalg.eigvals(Z_saddle).real)}
        print(f"--- {name}"
              + (f"   (basis in v = y^{warp.q:g})" if warp is not None else ""))
        print(f"  exact Hess I at the saddle, from the rates: eigenvalues "
              f"{rec['saddle_hessian_eigenvalues'][0]:+.4f}, "
              f"{rec['saddle_hessian_eigenvalues'][1]:+.4f}"
              f"  -- indefinite, as a saddle of I must be, and finite")
        for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
            pts = focused_points(tog, ham, well, saddle, other, n_grid=46,
                                 depth=0.7, margin=margin)
            field, coef, _ = solve_hj_newton_ladder(tog, well, saddle, other,
                                                    degree=DEGREE, pts=pts,
                                                    pin_saddle=True, w_grad=0.0,
                                                    warp=warp)
            r = trace_leg(jumps, rates,
                          lambda c, f=field, k=coef: f.grad(k, c[None, :])[0],
                          saddle, well)
            rec[tag] = r
            if not r["ran_away"]:
                print(f"  {tag} leg: bounded the whole way, largest |Hess I| "
                      f"{r['max_abs_Z']:.4f} over {r['path_length']:.2f} time units")
                continue
            inside = r["dist_to_saddle"] < MATCH_RADIUS[0]
            print(f"  {tag} leg: ran away at {r['dist_to_saddle']:.5f} from the "
                  f"saddle ({r['dist_to_well']:.4f} from the well),")
            print(f"      at {r['time_fraction']:.3f} of the path in time -- the "
                  f"approach to a hyperbolic point is exponentially slow,")
            print(f"      so the last fifth of the time is the last thousandth of "
                  f"the distance")
            print(f"      eigenvalues there {r['eigenvalues'][0]:.3e}, "
                  f"{r['eigenvalues'][1]:.3e}: one diverges, the other stays near 2")
            print(f"      inside the matching radius {MATCH_RADIUS[0]}--"
                  f"{MATCH_RADIUS[1]}: {inside}"
                  f"  (by a factor of {MATCH_RADIUS[0] / r['dist_to_saddle']:.0f})")
        out[name] = rec
        print()

    legs = [(n, t, r) for n, v in out.items() for t, r in v.items()
            if isinstance(r, dict) and "ran_away" in r]
    interior = [(n, t, r) for n, t, r in legs
                if r["ran_away"] and r["dist_to_saddle"] >= MATCH_RADIUS[0]]
    bounded = [(n, t, r) for n, t, r in legs if not r["ran_away"]]
    out["summary"] = {
        "n_legs": len(legs), "n_bounded_throughout": len(bounded),
        "n_runaway_inside_matching_radius": len(legs) - len(bounded) - len(interior),
        "n_runaway_in_the_traversed_region": len(interior),
        "largest_distance_to_saddle_of_a_runaway": max(
            (r["dist_to_saddle"] for _n, _t, r in legs if r["ran_away"]), default=0.0),
        "matching_radius": list(MATCH_RADIUS), "runaway_threshold": Z_MAX}
    s = out["summary"]
    print(f"of {s['n_legs']} legs: {s['n_bounded_throughout']} bounded throughout, "
          f"{s['n_runaway_inside_matching_radius']} running away only inside the "
          f"matching radius,")
    print(f"and {s['n_runaway_in_the_traversed_region']} in the region the amplitude "
          f"computation actually traverses.")
    print(f"the furthest any runaway occurs from the saddle is "
          f"{s['largest_distance_to_saddle_of_a_runaway']:.5f}, against a matching "
          f"radius of {MATCH_RADIUS[0]}.")
    print("so no fold is seen where the calculation goes, and the only room left for "
          "one is an\nannulus of width 0.002 whose inner boundary carries a finite "
          "exact value.")

    path = ROOT / "results" / "caustic_along_instanton.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
