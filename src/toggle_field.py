"""Separate I and phi as *fields* on the toggle switch, then test the transport law.

Why this route.  Predicting the amplitude from the rates alone means integrating the
characteristics of H(c, grad I) = 0 backwards from the saddle, and that fails here for
a structural reason, not a fixable one: backwards from a saddle the phase-space flow
expands along the escape path at rate mu_u and along the deterministic sheet p = 0 at
rate |mu_s|, and when |mu_s| > mu_u any error transverse to the Lagrangian manifold
outgrows the trajectory.  On the gauge family that ratio is 1.0 to 0.36, and the
predicted amplitude wandered over several units as the launch offset was varied, with
no plateau (see `instanton.amplitude_vs_eps`).  Projecting onto H = 0 does not help,
because the runaway direction lies inside that surface.

So the check is moved from a single number to the governing equation.  Write

    log pi(c; V) = -V I(c) + phi(c) + m(c)/V + ...

and fit that in V, pointwise, from exact lattice solves at several V.  This is a clean
separation: I sits in the coefficient linear in V, phi in the constant.  It gives both
fields at once, and -- by fitting a *cubic* to log pi over a lattice neighbourhood
rather than interpolating -- their first and second derivatives too, without ever
differentiating an interpolant.

Then the transport equation can be tested directly.  With Z = Hess I,

    b . grad phi + Tr H_pc + (1/2) Tr(Q Z) = 0,
    b = sum_r w_r e^{nu_r . grad I} nu_r,     Q = sum_r w_r e^{nu_r . grad I} nu_r nu_r^T,

and every term above is available from the fit, including div b = Tr H_pc + Tr(Q Z),
which is why no field has to be differentiated numerically a second time.

What a pass would mean.  The amplitude difference measured at the Maxwell point is
then not an unexplained number: it is the value of a field obeying a known first-order
PDE whose characteristics are the escape paths.  What a failure would mean is that the
1/V order of the WKB expansion is not what the derivation says it is, on a network
nobody built for the purpose.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toggle import JUMPS_2D, Toggle
from toggle_lattice import Seed, solve_at

RESULTS = Path(__file__).resolve().parent.parent / "results"

# monomials of a bivariate cubic, in the order the coefficients are read off below
_POWERS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2),
           (3, 0), (2, 1), (1, 2), (0, 3)]


def _design(d: np.ndarray) -> np.ndarray:
    return np.stack([d[:, 0] ** i * d[:, 1] ** j for i, j in _POWERS], axis=1)


def local_cubic(sites: np.ndarray, log_pi: np.ndarray, V: float, c_star,
                radius: int = 6):
    """(value, gradient, Hessian) of log pi at c_star, in concentration units.

    A cubic rather than a quadratic: the fitted second derivative of a quadratic is
    contaminated by the true cubic term over a neighbourhood of size radius/V, and
    that contamination enters Tr(Q Hess I) at the same order as the amplitude.
    """
    n_star = np.asarray(c_star, float) * V
    near = np.all(np.abs(sites - n_star) <= radius, axis=1)
    d = (sites[near] - n_star) / V
    y = log_pi[near]
    ok = np.isfinite(y)
    d, y = d[ok], y[ok]
    if len(d) < 2 * len(_POWERS):
        return None
    coef, *_ = np.linalg.lstsq(_design(d), y, rcond=None)
    grad = np.array([coef[1], coef[2]])
    hess = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
    return float(coef[0]), grad, hess


def fit_in_V(Vs, values):
    """Least squares of f(V) = -V a + b + c/V; returns (a, b, resid_rms)."""
    V = np.asarray(Vs, float)
    y = np.asarray(values, float)
    A = np.stack([-V, np.ones_like(V), 1.0 / V], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ sol
    return float(sol[0]), float(sol[1]), float(np.sqrt(np.mean(resid ** 2)))


def extract_fields(tog: Toggle, Vs, n_grid: int = 26, pad: float = 0.12):
    """I, phi and their derivatives on a grid spanning the two wells and the saddle."""
    lo, saddle, hi = tog.classify()
    seed = Seed(tog)
    solves = {}
    for V in Vs:
        proc, pi, sites, I, info = solve_at(tog, V, seed)
        with np.errstate(divide="ignore"):
            solves[V] = (sites, np.log(pi), info)

    box_lo = np.minimum.reduce([lo, saddle, hi]) - pad
    box_hi = np.maximum.reduce([lo, saddle, hi]) + pad
    box_lo = np.maximum(box_lo, 0.05)
    gx = np.linspace(box_lo[0], box_hi[0], n_grid)
    gy = np.linspace(box_lo[1], box_hi[1], n_grid)
    pts = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)

    out = {"c": [], "I": [], "phi": [], "gradI": [], "gradphi": [], "hessI": [],
           "resid_val": []}
    for c in pts:
        rows = []
        for V in Vs:
            sites, lp, _ = solves[V]
            r = local_cubic(sites, lp, V, c)
            if r is None:
                rows = None
                break
            rows.append(r)
        if rows is None:
            continue
        vals = [r[0] for r in rows]
        I_c, phi_c, rms = fit_in_V(Vs, vals)
        gI, gphi = np.zeros(2), np.zeros(2)
        for k in range(2):
            a, b, _ = fit_in_V(Vs, [r[1][k] for r in rows])
            gI[k], gphi[k] = a, b
        hI = np.zeros((2, 2))
        for i in range(2):
            for j in range(i, 2):
                a, _, _ = fit_in_V(Vs, [r[2][i, j] for r in rows])
                hI[i, j] = hI[j, i] = a
        out["c"].append(c)
        out["I"].append(I_c)
        out["phi"].append(phi_c)
        out["gradI"].append(gI)
        out["gradphi"].append(gphi)
        out["hessI"].append(hI)
        out["resid_val"].append(rms)
    for k in out:
        out[k] = np.asarray(out[k])
    out["fixed_points"] = (lo, saddle, hi)
    out["solves_info"] = {V: solves[V][2] for V in Vs}
    return out


def transport_residual(tog: Toggle, f):
    """b . grad phi + Tr H_pc + (1/2) Tr(Q Hess I), and the scale to compare it to."""
    c = f["c"]
    gI = f["gradI"]
    rates = tog.rate_list()
    n = len(c)
    b = np.zeros((n, 2))
    Q = np.zeros((n, 2, 2))
    tr_Hpc = np.zeros(n)

    h = 1e-06
    for nu, rate in zip(JUMPS_2D, rates):
        nuf = np.asarray(nu, float)
        w = np.asarray(rate(c), float)
        tilt = w * np.exp(gI @ nuf)
        b += tilt[:, None] * nuf
        Q += tilt[:, None, None] * np.outer(nuf, nuf)[None, :, :]
        dw = np.zeros((n, 2))
        for k in range(2):
            cp, cm = c.copy(), c.copy()
            cp[:, k] += h
            cm[:, k] -= h
            dw[:, k] = (np.asarray(rate(cp), float) - np.asarray(rate(cm), float)) / (2 * h)
        tr_Hpc += np.exp(gI @ nuf) * (dw @ nuf)

    tr_QZ = np.einsum("nij,nij->n", Q, f["hessI"])
    lhs = np.einsum("ni,ni->n", b, f["gradphi"])
    res = lhs + tr_Hpc + 0.5 * tr_QZ
    scale = np.abs(tr_Hpc) + 0.5 * np.abs(tr_QZ) + np.abs(lhs)
    return res, scale, {"b": b, "tr_Hpc": tr_Hpc, "tr_QZ": tr_QZ, "lhs": lhs}


def main(a1=1.960931, a2=2.0, beta=2.0, gamma=3.0, Vs=(110, 150, 200, 260, 340)):
    tog = Toggle(a1, a2, beta, gamma)
    lo, saddle, hi = tog.classify()
    print("=== the transport law, on the toggle switch, at its Maxwell point ===")
    print(f"a1 = {a1}, a2 = {a2}, beta = {beta}, gamma = {gamma}")
    print(f"wells ({lo[0]:.5f},{lo[1]:.5f}) / ({hi[0]:.5f},{hi[1]:.5f}), saddle ("
          f"{saddle[0]:.5f},{saddle[1]:.5f})")
    print()
    print(f"separating log pi = -V I + phi + m/V from exact solves at V = {list(Vs)}")
    f = extract_fields(tog, Vs)
    print(f"grid points with a usable cubic fit at every V: {len(f['c'])}")
    print(f"rms residual of the fit in V (should be small): median "
          f"{np.median(f['resid_val']):.2e}, max {f['resid_val'].max():.2e}")
    print()

    print("--- sanity: the extracted I reproduces known geometry ---")
    for tag, p in (("lower well", lo), ("saddle", saddle), ("upper well", hi)):
        k = int(np.argmin(np.linalg.norm(f["c"] - p, axis=1)))
        print(f"  {tag:12s} at grid point {np.round(f['c'][k], 4)}:  I = {f['I'][k]:+.6f}, |grad I| = "
              f"{np.linalg.norm(f['gradI'][k]):.2e}, phi = {f['phi'][k]:+.5f}")
    print("  (|grad I| should be near zero at all three; it is the check that the")
    print("   linear-in-V coefficient really is the quasipotential)")
    print()

    res, scale, parts = transport_residual(tog, f)
    ok = scale > 0
    rel = np.abs(res[ok]) / scale[ok]
    print("--- residual of  b.grad phi + Tr H_pc + (1/2) Tr(Q Hess I) = 0 ---")
    print(f"  |residual|:      median {np.median(np.abs(res)):.3e}, 90th pct "
          f"{np.percentile(np.abs(res), 90):.3e}")
    print(f"  term magnitudes: |b.grad phi| ~ {np.median(np.abs(parts['lhs'])):.3e}"
          f", |Tr H_pc| ~ {np.median(np.abs(parts['tr_Hpc'])):.3e}"
          f", |Tr(Q Z)/2| ~ {np.median(np.abs(parts['tr_QZ']) / 2):.3e}")
    print(f"  relative:        median {np.median(rel):.3e}, 90th pct {np.percentile(rel, 90):.3e}")
    print()

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "toggle_field.json").write_text(json.dumps({
        "a1": a1, "a2": a2, "beta": beta, "gamma": gamma, "Vs": list(map(float, Vs)),
        "n_grid_used": int(len(f["c"])),
        "fit_resid_median": float(np.median(f["resid_val"])),
        "residual_median": float(np.median(np.abs(res))),
        "residual_p90": float(np.percentile(np.abs(res), 90)),
        "relative_median": float(np.median(rel)),
        "relative_p90": float(np.percentile(rel, 90)),
        "phi_at_lo": float(f["phi"][int(np.argmin(np.linalg.norm(f["c"] - lo, axis=1)))]),
        "phi_at_hi": float(f["phi"][int(np.argmin(np.linalg.norm(f["c"] - hi, axis=1)))]),
    }, indent=2))
    print(f"written: {RESULTS / 'toggle_field.json'}")
    return tog, f, res, scale, parts


if __name__ == "__main__":
    main()
