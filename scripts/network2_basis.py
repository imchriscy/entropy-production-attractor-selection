"""Why the second network's amplitude was off, what fixed it, and what did not.

The manuscript reported the second toggle network's amplitude as 13.9 percent wrong
and attributed it, without evidence, to a y^{3/2} branch point near a well.  Half of
that guess is right and the framing is not.  Three things are established here.

1.  The branch point is real and it made the basis formally divergent.  A monomial
    basis converges only inside the domain of analyticity of what it represents.  For
    a Hill function a/(1 + y^beta) with beta = 3/2 that domain stops at y = 0, and the
    ratio of the collocation region's reach to the distance to the singularity is the
    convergence ratio.  For the branch containing the well at y = 0.154 it is 4.7,
    which is not slow convergence but none.  For every branch of the first network,
    and for the same branch after the fix, it is 0.63 to 0.87.

2.  Building the basis in v = sqrt(y) removes it.  Then a/(1 + y^{3/2}) is a/(1 + v^3),
    the nearest singularity is a pole at |v| = 1 instead of a branch point at 0, and
    the ratio falls to 0.63.  The change of variable is exact -- the chain rule is
    carried through the field and both monomial-derivative helpers, checked against
    finite differences in tests/test_warp.py -- and switching it off reproduces every
    earlier number, including the first network's amplitude to all five digits.
    On the affected branch the Hamilton-Jacobi residual falls by a factor of 23 and
    the barrier stops moving with polynomial degree: a spread of 1.4e-6 where it was
    1.0e-4.

3.  The residual error is not the basis, and it is not significant.  With the fix the
    prediction is -0.0964(8) over degrees 12 to 14 against a lattice measurement of
    -0.0854(79), which is 1.4 sigma.  It sits entirely in the lower leg, whose field
    is fine -- residual 7e-6, barrier stable to 5e-5 -- but whose amplitude integral
    has no plateau in the matching radius at any collocation depth tried, drifting by
    0.02 while the upper leg drifts by a comparable amount in the same direction.  The
    prediction is the difference of the two, and on the first network those drifts
    cancel to 2e-4 while here they cancel to 2e-3.  So the limitation is the saddle
    boundary layer's first-order expansion, not the representation of the field.  The
    saddle's eigenvalue ratio, the usual suspect, is 8.2 here against 10.0 on the
    network that works, so it is not that either.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from amplitude_pde import focused_points, hybrid_leg, solve_hj_newton_ladder  # noqa: E402
from instanton import JumpHamiltonian  # noqa: E402
from predict_amplitude import NETWORKS, RADII, plateau  # noqa: E402
from toggle import JUMPS_2D, Toggle  # noqa: E402
from toggle_hj import PowerWarp  # noqa: E402

DEGREES = (12, 13, 14)
WARP = PowerWarp(0.5, axis=1)


def poles_of(n: float) -> list[complex]:
    """Solutions of u^n = -1 on the principal branch, at unit modulus.

    The arguments are pi(2k+1)/n, and only those landing in (-pi, pi] are solutions:
    for n = 3/2 that leaves exp(+-2 i pi/3) and not the exp(2 i pi) an unfiltered
    enumeration produces, which is the real point u = 1 and would put a spurious
    singularity between the wells.
    """
    ks = range(-int(np.ceil(n)) - 1, int(np.ceil(n)) + 2)
    args = [np.pi * (2 * k + 1) / n for k in ks]
    return [complex(np.cos(a), np.sin(a)) for a in args if -np.pi < a <= np.pi]


def nearest_singularity(u: float, n: float) -> float:
    """Distance from u on the real axis to the nearest singularity of a/(1 + x^n)."""
    d = min(abs(complex(u, 0.0) - p) for p in poles_of(n))
    # a non-integer exponent also branches at the origin, on the axis the wells sit on
    return min(d, u) if n != round(n) else d


def singularities(beta: float, gamma: float):
    return lambda u, axis: nearest_singularity(u, gamma if axis == 0 else beta)


def ratios(tog: Toggle, warp=None) -> dict:
    """Reach over distance-to-singularity, per branch and per axis."""
    lo, saddle, hi = tog.classify()
    near = singularities(tog.beta, tog.gamma)
    out = {}
    for tag, well in (("lo", lo), ("hi", hi)):
        rec = {}
        for axis in (0, 1):
            u, s = float(well[axis]), float(saddle[axis])
            if warp is not None and axis == warp.axis:
                # in v the exponent is divided by q, and the well moves with it
                v, vs = u ** warp.q, s ** warp.q
                n = (tog.beta if axis == 1 else tog.gamma) / warp.q
                rec[f"axis{axis}"] = abs(vs - v) / nearest_singularity(v, n)
            else:
                rec[f"axis{axis}"] = abs(s - u) / near(u, axis)
        rec["binding"] = max(rec.values())
        out[tag] = rec
    return out


def field_quality(tog: Toggle, warp, margin: float, depth: float = 0.7) -> dict:
    lo, saddle, hi = tog.classify()
    ham = JumpHamiltonian(np.asarray(JUMPS_2D, float), tog.rate_list())
    out = {}
    for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
        pts = focused_points(tog, ham, well, saddle, other, n_grid=46,
                             depth=depth, margin=margin)
        bars, hjs = [], []
        for deg in DEGREES:
            f, coef, info = solve_hj_newton_ladder(tog, well, saddle, other,
                                                   degree=deg, pts=pts,
                                                   pin_saddle=True, w_grad=0.0,
                                                   warp=warp)
            bars.append(float(f.value(coef, saddle[None, :])[0]))
            hjs.append(info["hj_rms_relative"])
        out[tag] = {"barriers": bars, "barrier_spread": float(np.ptp(bars)),
                    "hj_rms_relative": hjs, "hj_at_top_degree": hjs[-1]}
    return out


def amplitude(tog: Toggle, warp, margin: float) -> dict:
    lo, saddle, hi = tog.classify()
    jumps = np.asarray(JUMPS_2D, float)
    rates = tog.rate_list()
    ham = JumpHamiltonian(jumps, rates)
    legs = {}
    for tag, (well, other) in (("lo", (lo, hi)), ("hi", (hi, lo))):
        pts = focused_points(tog, ham, well, saddle, other, n_grid=46,
                             depth=0.7, margin=margin)
        per_degree = []
        for deg in DEGREES:
            f, coef, _ = solve_hj_newton_ladder(tog, well, saddle, other,
                                               degree=deg, pts=pts,
                                               pin_saddle=True, w_grad=0.0,
                                               warp=warp)
            gI = lambda c, f=f, k=coef: f.grad(k, c[None, :])[0]
            hI = lambda c, f=f, k=coef: f.hess(k, np.atleast_2d(c))[0]
            per_degree.append([hybrid_leg(jumps, rates, gI, hI, saddle, well,
                                          r_match=r)["d_phi"] for r in RADII])
        legs[tag] = per_degree
    values = [plateau(RADII, [legs["hi"][i][j] - legs["lo"][i][j]
                              for j in range(len(RADII))])[0]
              for i in range(len(DEGREES))]
    return {"per_degree_plateau": values,
            "prediction": float(np.mean(values)),
            "uncertainty": float(np.std(values)),
            "leg_drift_over_radius": {
                t: [legs[t][-1][0], legs[t][-1][-1]] for t in ("lo", "hi")}}


def measurement_spread() -> dict:
    """The width of the lattice measurement itself, by jackknife over volumes.

    The manuscript quoted the second network's amplitude as 13.9 percent wrong
    without an error bar on the measurement, and that turns out to be the whole
    story: the truncation order the identity closure selects there carries a
    condition number of 1.4e8, and dropping one volume at a time moves the answer
    from -0.066 to -0.098.  The spread is 12.6 percent of the value, so the quoted
    discrepancy is smaller than the measurement's own uncertainty.  The order the
    closure rejects is three orders of magnitude better conditioned and lands within
    0.2 sigma of the prediction, which is worth reporting rather than hiding: the
    prediction sits between the two truncations and agrees with each inside its own
    error bar.
    """
    r = json.loads((ROOT / "results" / "fit_robustness.json").read_text())
    out = {}
    for name, orders in (("beta2_gamma3", (3, 4)), ("beta15_gamma4", (3, 4))):
        rows = r[name]["rows"]
        rec = {}
        for n in orders:
            sel = [x for x in rows if x["n_terms"] == n]
            drops = [x["amplitude"] for x in sel
                     if x["perturbation"].startswith("drop")]
            full = next(x for x in sel if x["perturbation"] == "full set")
            rec[f"{n}_terms"] = {
                "full_set": full["amplitude"],
                "jackknife_mean": float(np.mean(drops)),
                "jackknife_sd": float(np.std(drops, ddof=1)),
                "jackknife_range": [float(np.min(drops)), float(np.max(drops))],
                "identity_residual": abs(full["identity_residual"]),
                "median_cond": float(np.median([x["cond"] for x in sel]))}
        out[name] = rec
    return out


def main() -> None:
    out = {}
    print("=== convergence ratio: the region's reach over the nearest singularity ===")
    print("greater than one is not slow convergence, it is none\n")
    for name, (params, measured, measured_err, margin) in NETWORKS.items():
        tog = Toggle(*params)
        r = ratios(tog)
        out.setdefault(name, {})["ratios"] = r
        for tag in ("lo", "hi"):
            print(f"  {name:<16} {tag} branch: x {r[tag]['axis0']:.2f}, "
                  f"y {r[tag]['axis1']:.2f}   binding {r[tag]['binding']:.2f}"
                  + ("   <- divergent" if r[tag]["binding"] > 1 else ""))
    tog2 = Toggle(*NETWORKS["beta15_gamma4"][0])
    r2 = ratios(tog2, WARP)
    out["beta15_gamma4"]["ratios_warped"] = r2
    print(f"  beta15_gamma4    hi branch in v = sqrt(y): "
          f"binding {r2['hi']['binding']:.2f}   <- fixed")

    margin = NETWORKS["beta15_gamma4"][3]
    print("\n=== field quality on network 2, before and after ===")
    for tag_w, warp in (("y", None), ("sqrt(y)", WARP)):
        q = field_quality(tog2, warp, margin)
        out["beta15_gamma4"][f"field_{tag_w}"] = q
        for t in ("lo", "hi"):
            print(f"  basis in {tag_w:<8} {t} branch: HJ residual "
                  f"{q[t]['hj_at_top_degree']:.2e}, barrier spread over degrees "
                  f"{q[t]['barrier_spread']:.1e}")

    print("\n=== the amplitude, with the basis fixed ===")
    a = amplitude(tog2, WARP, margin)
    measured, measured_err = NETWORKS["beta15_gamma4"][1], NETWORKS["beta15_gamma4"][2]
    sigma = abs(a["prediction"] - measured) / float(
        np.hypot(a["uncertainty"], measured_err))
    a.update({"measured": measured, "measured_err": measured_err, "sigma": sigma})
    out["beta15_gamma4"]["amplitude_warped"] = a
    print(f"  plateaux at degrees {DEGREES}: "
          + ", ".join(f"{v:+.5f}" for v in a["per_degree_plateau"]))
    print(f"  predicted {a['prediction']:+.5f} +- {a['uncertainty']:.5f} "
          f"against measured {measured:+.5f} +- {measured_err:.5f}"
          f"   -> {sigma:.2f} sigma")
    for t in ("lo", "hi"):
        d = a["leg_drift_over_radius"][t]
        print(f"  {t} leg drifts {d[0]:+.5f} to {d[1]:+.5f} over the matching radius"
              f"   (no plateau of its own; only the difference has one)")

    print("\n=== how wide the lattice measurement itself is ===")
    spread = measurement_spread()
    out["measurement_spread"] = spread
    pred, pred_err = a["prediction"], a["uncertainty"]
    for name, rec in spread.items():
        print(f"  {name}")
        for order, s in rec.items():
            print(f"    {order:<9} full set {s['full_set']:+.5f}, jackknife "
                  f"{s['jackknife_mean']:+.5f}({s['jackknife_sd'] * 1e5:.0f})"
                  f"  [{s['jackknife_range'][0]:+.5f},{s['jackknife_range'][1]:+.5f}]"
                  f"  identity {s['identity_residual']:.1e}, "
                  f"cond {s['median_cond']:.1e}")
    print("\n  network 2, prediction against each truncation of the measurement:")
    comparison = {}
    for order in ("3_terms", "4_terms"):
        s = spread["beta15_gamma4"][order]
        sig = abs(pred - s["jackknife_mean"]) / float(
            np.hypot(pred_err, s["jackknife_sd"]))
        comparison[order] = {"sigma": sig, "measured": s["jackknife_mean"],
                             "measured_err": s["jackknife_sd"]}
        print(f"    {order:<9} {pred:+.5f}({pred_err * 1e5:.0f}) against "
              f"{s['jackknife_mean']:+.5f}({s['jackknife_sd'] * 1e5:.0f})"
              f"   -> {sig:.2f} sigma")
    s1 = spread["beta2_gamma3"]["3_terms"]
    sig1 = abs(-0.02215 - s1["jackknife_mean"]) / float(
        np.hypot(0.00063, s1["jackknife_sd"]))
    comparison["network1_3_terms"] = {"sigma": sig1}
    print(f"  network 1, for comparison: -0.02215(63) against "
          f"{s1['jackknife_mean']:+.5f}({s1['jackknife_sd'] * 1e5:.0f})"
          f"   -> {sig1:.2f} sigma")
    out["comparison"] = comparison

    path = ROOT / "results" / "network2_basis.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
