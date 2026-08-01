"""Measure how the escape-rate prefactor of a jump process depends on circulation.

The experiment.  `gauge_jump` supplies a one-parameter family of two-dimensional
lattice jump processes that share one quasipotential I exactly and differ only in
their circulation lambda.  At lambda = 0 each jump direction balances on its own,
so that member is *exactly reversible* and serves as the reference.  Since the
Arrhenius exponent is common to the whole family,

    T_lambda(V) / T_0(V) = A_0(V) / A_lambda(V) ---> A_0 / A_lambda,

so the ratio of mean first passage times isolates the irreversible part of the
prefactor with the barrier never entering.  That matters because the barrier
would otherwise be needed to about 1e-6 absolute, and because exact linear
solves stay conditioned only while V dI <~ 20.

Reading the numbers.  Convergence of a prefactor in V was measured in one
dimension to be O(V^{-1/2}), so each ratio is extrapolated with

    R(V) = R_inf (1 + a / sqrt(V)),

fitted over the accessible V range.  R_inf = 1 for all lambda would say
circulation leaves the prefactor alone; anything else is the correction that
Falasco & Esposito (RMP 2025) record as unknown for multidimensional jump
processes.

Truncation.  The lattice box is shrunk as V grows, keeping the region where
V (I - I_min) <~ 30, and the stationary mass landing on the boundary is reported
so the truncation is checked instead of trusted.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gauge_jump import JUMPS_2D, TiltedQuartic, check_positivity, gauge_rates
from jump_process import LatticeJumpProcess

RESULTS = Path(__file__).resolve().parent.parent / "results"
DEPTH = 22.0
TARGET_RADIUS = 0.1
X_SAFE = (0.0, 2.0)


def adaptive_box(pot: TiltedQuartic, V: float):
    """Smallest box holding every state with V (I - I_min) <= DEPTH.

    Clipped to X_SAFE: the gauge terms carry a factor exp(-d_1 I), so letting the
    box reach where the quartic is steep would make a rate negative rather than
    merely wasteful.  At the V used here the unclipped box is inside X_SAFE
    anyway, so the clip only bites at the smallest V.
    """
    lo, hi, saddle = pot.wells_and_saddle()
    i_min = min(float(pot.I(lo)[0]), float(pot.I(hi)[0]))
    xs = np.linspace(-2.0, 4.0, 20001)
    on_axis = pot.I(np.stack([xs, np.full_like(xs, pot.y0)], axis=1)) - i_min
    ok = xs[on_axis <= DEPTH / V]
    x_lo = max(ok.min(), X_SAFE[0])
    x_hi = min(ok.max(), X_SAFE[1])
    dy = np.sqrt(2.0 * DEPTH / (V * pot.B))
    c_lo = np.array([x_lo, pot.y0 - dy])
    c_hi = np.array([x_hi, pot.y0 + dy])
    return c_lo, c_hi


def build(pot: TiltedQuartic, V: float, lam: float):
    c_lo, c_hi = adaptive_box(pot, V)
    return (
        LatticeJumpProcess(
            jumps=JUMPS_2D,
            rates=gauge_rates(pot, lam),
            box=np.floor(c_hi * V).astype(int),
            origin=np.ceil(c_lo * V).astype(int),
        ),
        c_lo,
        c_hi,
    )


def fit_sqrt(Vs, R):
    """R(V) = R_inf (1 + a / sqrt(V)); returns (R_inf, a, rms of log residual)."""
    Vs, R = np.asarray(Vs, float), np.asarray(R, float)
    best = None
    for r_inf in np.linspace(0.5 * R.min(), 2.0 * R.max(), 4001):
        if r_inf <= 0:
            continue
        y = R / r_inf - 1.0
        a = float(np.dot(y, 1 / np.sqrt(Vs)) / np.dot(1 / np.sqrt(Vs), 1 / np.sqrt(Vs)))
        res = float(np.sum((y - a / np.sqrt(Vs)) ** 2))
        if best is None or res < best[0]:
            best = (res, r_inf, a)
    res, r_inf, a = best
    return r_inf, a, float(np.sqrt(res / len(Vs)))


def main(lams, Vs):
    pot = TiltedQuartic()
    lo, hi, saddle = pot.wells_and_saddle()
    b_lo, b_hi = pot.barriers()
    print(f"quasipotential shared by the whole family: wells {lo[0]:.5f} / {hi[0]:.5f}, saddle "
          f"{saddle[0]:.5f}")
    print(f"escaping the shallow well: dI = {b_hi:.8f}   (V dI <= {max(Vs) * b_hi:.1f})")
    print()

    out = {"barrier": b_hi, "lams": list(map(float, lams)), "Vs": list(map(float, Vs)),
           "log_T": {}, "edge_mass": {}, "n_states": {}, "min_rate": {}}

    for lam in lams:
        print(f"--- lambda = {lam:.3f} ---")
        print("     V | states |   solve |  min rate |  edge mass |        log T")
        out["log_T"][str(lam)] = []
        out["edge_mass"][str(lam)] = []
        out["n_states"][str(lam)] = []
        out["min_rate"][str(lam)] = []
        for V in Vs:
            jp, c_lo, c_hi = build(pot, V, lam)
            grid = jp.coords() / V
            exact_min = min(float(np.min(r(grid))) for r in gauge_rates(pot, lam))
            t = time.time()
            _, edge = jp.stationary(V)
            target = jp.target_ball(V, lo, TARGET_RADIUS)
            start = np.round(hi * V).astype(int)
            T = jp.mfpt(V, start, target)
            dt = time.time() - t
            log_T = float(np.log(T))
            print(f"  {V:5.0f} | {jp.n_states:6d} | {dt:6.1f}s | {exact_min:9.4f} | "
                  f"{edge:10.1e} | {log_T:12.6f}")
            out["log_T"][str(lam)].append(log_T)
            out["edge_mass"][str(lam)].append(float(edge))
            out["n_states"][str(lam)].append(int(jp.n_states))
            out["min_rate"][str(lam)].append(exact_min)
        print()

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "prefactor_ratio.json").write_text(json.dumps(out, indent=2))

    print("=== ratio to the reversible member, exponential cancels exactly ===")
    base = np.array(out["log_T"][str(lams[0])])
    print("  lambda |" + "".join(f"  R(V={V:.0f})" for V in Vs) + " |    R_inf |      a |    rms")
    for lam in lams[1:]:
        R = np.exp(np.array(out["log_T"][str(lam)]) - base)
        r_inf, a, rms = fit_sqrt(Vs, R)
        print(f"  {lam:6.3f} |" + "".join(f" {r:9.5f}" for r in R)
              + f" | {r_inf:8.5f} | {a:6.3f} | {rms:.1e}")
    out["ratio_fit"] = {
        str(lam): dict(zip(("R_inf", "a", "rms"),
                           fit_sqrt(Vs, np.exp(np.array(out["log_T"][str(lam)]) - base))))
        for lam in lams[1:]
    }
    (RESULTS / "prefactor_ratio.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(lams=[*(0.0, 0.1, 0.2, 0.3, 0.4)],
         Vs=[*(120, 180, 260, 360, 480, 640)])
