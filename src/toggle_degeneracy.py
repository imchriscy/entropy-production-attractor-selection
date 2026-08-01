"""Locate the Maxwell point of the toggle switch and read the amplitude off it.

The design problem.  To show that the amplitude decides at degeneracy one has to
sit exactly where the two wells are equally deep, and the well depth is the one
thing that cannot be computed to the accuracy required: an absolute error d enters
the ratio as e^{V d}, so at V = 300 the depths would be needed to ~1e-3, and gMAM
delivers 1e-4 only after careful tuning.

The way out is not to compute them at all.  The WKB form at the two wells gives

    d(V, a1) := log[ pi(x_lo) / pi(x_hi) ] = -V [ I(x_lo) - I(x_hi) ] + (phi_lo - phi_hi) + O(1/V),

so scanning a1 through the point where I(x_lo) = I(x_hi) kills the linear term
there and every V returns the same value.  Plotted against a1, the lines measured
at different V therefore pivot about a single point whose abscissa is the Maxwell
point and whose ordinate is the amplitude difference.  Neither number needs the
quasipotential.

Two choices that matter.

Point values of pi, not basin masses.  A basin mass carries the Gaussian volume
sqrt(det Sigma) of its well, so a mass ratio mixes the amplitude with local
curvature that then has to be modelled and subtracted.  At degeneracy the ratio of
point values *is* the amplitude, with nothing to subtract.  The local Gaussian
ratio is reported anyway, as a control: it is O(1) here, so a reader can see that
the measured effect is not that quantity in disguise.

Parameters near the cusp.  At a2 = 3 the barrier at the Maxwell point is ~0.27, so
V (barrier) passes 20 before V = 75 and the solve degrades before the asymptotics
begin.  At a2 = 2 the bistable window is narrow and the Maxwell point carries a
barrier of ~0.052, which keeps V (barrier) near 18 even at V = 350.  The whole
measurement lives or dies on that choice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toggle import Toggle
from toggle_lattice import Seed, log_pi_at, solve_at

RESULTS = Path(__file__).resolve().parent.parent / "results"


def measure(tog: Toggle, V: float, seed: Seed | None = None):
    cls = tog.classify()
    if cls is None:
        raise ValueError("not bistable")
    lo, saddle, hi = cls
    if seed is None:
        seed = Seed(tog)
    proc, pi, sites, I, info = solve_at(tog, V, seed)
    with np.errstate(divide="ignore"):
        log_pi = np.log(pi)
    d = log_pi_at(sites, log_pi, V, lo) - log_pi_at(sites, log_pi, V, hi)

    def I_at(p):
        k = int(np.argmin(np.linalg.norm(sites / V - p, axis=1)))
        return float(I[k])

    return {
        "d_log_pi": float(d),
        "n_states": info["n_states"],
        "edge_mass": info["edge_mass"],
        "n_nonpositive": info["n_nonpositive"],
        "depth": info["depth"],
        "V_barrier_lo": V * (I_at(saddle) - I_at(lo)),
        "V_barrier_hi": V * (I_at(saddle) - I_at(hi)),
    }


def separate_in_V(Vs, d_of_V):
    """Split d(V) = -V g + k + m/V into the depth difference g and the amplitude k.

    Reading the amplitude off the geometric pivot of the lines d_V(a1) is the
    obvious thing and it is a bad estimator: those lines have slopes of order
    -100 to -400, so the horizontal uncertainty of the crossing, small as it is,
    is amplified into a vertical uncertainty as large as the amplitude itself.
    (Measured: -0.050 +- 0.044.  Useless.)

    Fitting in V instead puts the amplitude in the *intercept*, where it is
    directly conditioned by the data rather than inferred from an intersection of
    steep lines.  The 1/V column absorbs the leading subasymptotic correction,
    without which the intercept is biased by a drift visible in the residuals.
    """
    V = np.asarray(Vs, float)
    y = np.asarray([d_of_V[v] for v in Vs], float)
    A = np.stack([-V, np.ones_like(V), 1.0 / V], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ sol
    dof = max(len(V) - 3, 1)
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    return {"g": float(sol[0]), "k": float(sol[1]), "m": float(sol[2]),
            "g_err": float(np.sqrt(cov[0, 0])), "k_err": float(np.sqrt(cov[1, 1])),
            "resid_rms": float(np.sqrt(np.mean(resid ** 2)))}


def amplitude_at_degeneracy(a1s, per_a1):
    """Zero of g(a1), and k there, both by linear fits across a1."""
    x = np.asarray(a1s, float)
    g = np.array([per_a1[a]["g"] for a in a1s])
    k = np.array([per_a1[a]["k"] for a in a1s])
    g_err = np.array([per_a1[a]["g_err"] for a in a1s])
    k_err = np.array([per_a1[a]["k_err"] for a in a1s])

    gs, gi = np.polyfit(x, g, 1)
    a1_star = float(-gi / gs)
    ks, ki = np.polyfit(x, k, 1)
    k_star = float(ks * a1_star + ki)

    da1 = float(np.sqrt(np.mean(g_err ** 2)) / abs(gs))
    k_star_err = float(np.sqrt(np.mean(k_err ** 2) + (ks * da1) ** 2))
    return a1_star, da1, k_star, k_star_err, float(gs), float(ks)


def main(a2=2.0, beta=2.0, gamma=3.0,
         a1s=(1.94, 1.95, 1.96, 1.97, 1.98),
         Vs=(120, 170, 240, 340)):
    print("=== toggle switch: the Maxwell point, located without computing a barrier ===")
    print(f"a2 = {a2}, beta = {beta}, gamma = {gamma}   (beta != gamma, so no swap symmetry)")
    print()
    print("d(V, a1) = log pi(x_lo) - log pi(x_hi), from the exact stationary law on a")
    print("depth-carved sublattice.  Where the wells are equally deep the V dependence")
    print("vanishes, so the lines pivot there and the pivot height is phi_lo - phi_hi.")
    print()

    seeds = {a1: Seed(Toggle(a1, a2, beta, gamma)) for a1 in a1s}
    d = {}
    for V in Vs:
        print(f"--- V = {V} ---")
        print("     a1 | states | nonpos |  edge mass | depth | V*barrier lo/hi |            d")
        for a1 in a1s:
            tog = Toggle(a1, a2, beta, gamma)
            r = measure(tog, V, seeds[a1])
            d[V, a1] = r["d_log_pi"]
            flag = "" if r["n_nonpositive"] == 0 else "  <-- CONDITIONING FAILED"
            print(f"  {a1:6.4f} | {r['n_states']:6d} | {r['n_nonpositive']:6d} | "
                  f"{r['edge_mass']:10.2e} | {r['depth']:5.1f} | "
                  f"{r['V_barrier_lo']:6.2f} /{r['V_barrier_hi']:6.2f} | "
                  f"{r['d_log_pi']:+12.6f}{flag}")
        print()

    print("=== separating the exponent from the amplitude, one a1 at a time ===")
    print("fit d(V) = -V g + k + m/V:  g is the well-depth difference, k the amplitude")
    print()
    print("     a1 |          g +- err |            k +- err |  resid rms")
    per_a1 = {}
    for a1 in a1s:
        f = separate_in_V(list(Vs), {V: d[V, a1] for V in Vs})
        per_a1[a1] = f
        print(f"  {a1:6.4f} | {f['g']:+11.7f} {f['g_err']:.1e} | "
              f"{f['k']:+11.6f} {f['k_err']:.1e} | {f['resid_rms']:.2e}")
    print()

    a1_star, a1_err, k_star, k_err, dg, dk = amplitude_at_degeneracy(list(a1s), per_a1)
    print("=== at the Maxwell point ===")
    print(f"  dg/d a1 = {dg:+.6f}   so g = 0 at   a1* = {a1_star:.6f} +- {a1_err:.1e}")
    print(f"  dk/d a1 = {dk:+.6f}")
    print()
    print(f"  amplitude   phi_lo - phi_hi = {k_star:+.6f} +- {k_err:.1e}")
    print(f"  ratio       pi(x_lo)/pi(x_hi) = {np.exp(k_star):.6f}   ("
          f"{100 * (np.exp(k_star) - 1):+.2f}% away from the coin flip)")
    if abs(k_star) > 4 * k_err:
        print(f"  -> resolved at {abs(k_star) / k_err:.0f} sigma: equal depths do NOT give equal occupation")
    else:
        print("  -> NOT resolved; the measurement is consistent with equal occupation")
    print()
    d_star, d_sd = k_star, k_err
    a1_sd = a1_err

    tog = Toggle(a1_star, a2, beta, gamma)
    cls = tog.classify()
    out = {"a2": a2, "beta": beta, "gamma": gamma,
           "a1s": list(map(float, a1s)), "Vs": list(map(float, Vs)),
           "d": {f"{V}|{a1}": d[V, a1] for V in Vs for a1 in a1s},
           "a1_star": a1_star, "a1_star_spread": a1_sd,
           "d_star": d_star, "d_star_spread": d_sd}
    if cls is not None:
        lo, sd, hi = cls
        print("at the Maxwell point:")
        print(f"  wells    ({lo[0]:.6f}, {lo[1]:.6f})  and  ({hi[0]:.6f}, {hi[1]:.6f})")
        print(f"  saddle   ({sd[0]:.6f}, {sd[1]:.6f})")
        print(f"  vorticity at the wells   {tog.vorticity(lo):+.6f}  /  {tog.vorticity(hi):+.6f}")
        print(f"  unstable eigenvalue at the saddle  mu_u = {tog.unstable_eigenvalue(sd):.6f}")
        print("  local Gaussian log ratio (control, not used above) = "
              f"{tog.gaussian_log_ratio(lo, hi):+.6f}")
        out.update({"lo": lo.tolist(), "saddle": sd.tolist(), "hi": hi.tolist(),
                    "vorticity_lo": tog.vorticity(lo), "vorticity_hi": tog.vorticity(hi),
                    "mu_u": tog.unstable_eigenvalue(sd),
                    "gaussian_log_ratio": tog.gaussian_log_ratio(lo, hi)})

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "toggle_degeneracy.json").write_text(json.dumps(out, indent=2))
    print()
    print(f"written: {RESULTS / 'toggle_degeneracy.json'}")


if __name__ == "__main__":
    main()
