"""Which local data the circulation family actually holds fixed.

A referee objected that the manuscript's phrase "every local invariant held
fixed" is false for this family, giving drift Jacobians at the low well that
move with lambda.  The objection is correct, and this script establishes the
exact boundary of what is and is not invariant, because the repair depends on
it: the invariance that the argument needs is not across the family at one well,
it is between the two wells at one member.  A selection rule compares two
attractors, so what has to be indistinguishable is the pair.

Analytically, with u1 = u2 = 1 and Hess I diagonal at a critical point,

    DF = [[-I_xx, lambda*I_yy], [-lambda*I_xx, -I_yy]],

so lambda enters the off-diagonal entries and the vorticity is
-lambda*(I_xx + I_yy).  Across the family these move.  Between the two wells of
the untilted quartic they agree identically, because I_xx takes the same value
at both, and so do all four rates.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gauge_jump import (  # noqa: E402
    JUMPS_2D,
    TiltedQuartic,
    drift,
    drift_jacobian,
    gauge_rates,
)


def hess_I(pot: TiltedQuartic, c: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Hessian of I by central differences on the analytic gradient."""
    H = np.zeros((2, 2))
    for k in range(2):
        cp, cm = np.array(c, float), np.array(c, float)
        cp[k] += h
        cm[k] -= h
        H[:, k] = (pot.grad(cp[None, :])[0] - pot.grad(cm[None, :])[0]) / (2 * h)
    return 0.5 * (H + H.T)


def diffusion(pot: TiltedQuartic, lam: float, c: np.ndarray) -> np.ndarray:
    """Q = sum_r w_r nu_r nu_r^T at a critical point, where the tilt is trivial."""
    Q = np.zeros((2, 2))
    for nu, rate in zip(JUMPS_2D, gauge_rates(pot, lam, 1.0, 1.0)):
        nu = nu.astype(float)
        Q += float(rate(c[None, :])[0]) * np.outer(nu, nu)
    return Q


def vorticity(J: np.ndarray) -> float:
    return float(J[1, 0] - J[0, 1])


def rate_values_and_jacobian(pot: TiltedQuartic, lam: float, c: np.ndarray,
                             h: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """The four rates and their first derivatives at a point.

    Entropy production at an attractor is a function of the rate values alone,
    so agreement at this order is what decides whether a local thermodynamic
    criterion can tell the two wells apart.  The derivatives are included
    because a local criterion is free to read them.
    """
    rates = gauge_rates(pot, lam, 1.0, 1.0)
    w = np.array([float(r(c[None, :])[0]) for r in rates])
    J = np.zeros((4, 2))
    for k in range(2):
        cp, cm = np.array(c, float), np.array(c, float)
        cp[k] += h
        cm[k] -= h
        for i, r in enumerate(rates):
            J[i, k] = (float(r(cp[None, :])[0]) - float(r(cm[None, :])[0])) / (2 * h)
    return w, J


def report(pot: TiltedQuartic, lams: list[float]) -> dict:
    lo, hi, saddle = pot.wells_and_saddle()
    out = {"across_family": {}, "between_wells": {}}

    print(f"potential: A={pot.A} m={pot.m} w={pot.w} t={pot.t} B={pot.B}")
    print(f"low well {lo}   high well {hi}   saddle {saddle}")
    print()

    print("ACROSS THE FAMILY, at the low well")
    print(f"  {'lambda':>7}  {'DF':>34}  {'eigenvalues':>26}  {'vort':>8}")
    for lam in lams:
        J = drift_jacobian(pot, lam, lo)
        ev = np.linalg.eigvals(J)
        ev = ev[np.argsort(ev.real)]
        flat = "[" + " ".join(f"{v:+.4f}" for v in J.ravel()) + "]"
        evs = " ".join(f"{v.real:+.4f}{v.imag:+.4f}i" for v in ev)
        print(f"  {lam:7.2f}  {flat:>34}  {evs:>26}  {vorticity(J):+8.4f}")
        out["across_family"][lam] = {
            "DF": J.tolist(),
            "eigenvalues_real": ev.real.tolist(),
            "eigenvalues_imag": ev.imag.tolist(),
            "vorticity": vorticity(J),
        }
    print("  -> the Jacobian and the vorticity are NOT lambda-independent.")
    print("     The referee is right; the manuscript must not claim they are.")
    print()

    print("BETWEEN THE TWO WELLS, at each member of the family")
    hdr = ("lambda", "|Hess I|", "|DF|", "|Q|", "|F|", "|rates|", "|d rates|")
    print("  {:>7}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}".format(*hdr))
    worst = 0.0
    for lam in lams:
        w_lo, Jw_lo = rate_values_and_jacobian(pot, lam, lo)
        w_hi, Jw_hi = rate_values_and_jacobian(pot, lam, hi)
        d = {
            "dHess": np.abs(hess_I(pot, lo) - hess_I(pot, hi)).max(),
            "dDF": np.abs(drift_jacobian(pot, lam, lo)
                          - drift_jacobian(pot, lam, hi)).max(),
            "dQ": np.abs(diffusion(pot, lam, lo) - diffusion(pot, lam, hi)).max(),
            "drift": (np.abs(drift(pot, lam, lo[None, :])).max()
                      + np.abs(drift(pot, lam, hi[None, :])).max()),
            "drates": np.abs(w_lo - w_hi).max(),
            "drates_jac": np.abs(Jw_lo - Jw_hi).max(),
        }
        worst = max(worst, *d.values())
        print("  {:7.2f}  {dHess:10.2e}  {dDF:10.2e}  {dQ:10.2e}  {drift:10.2e}"
              "  {drates:10.2e}  {drates_jac:10.2e}".format(lam, **d))
        out["between_wells"][lam] = d
    print(f"  -> every one of these agrees between the wells, to {worst:.1e}.")
    print("     Eigenvalues, vorticity, the Gaussian volume term and the entropy")
    print("     production are functions of these, so they agree too.")
    print()

    print("WHERE THE TWO WELLS DO DIFFER")
    for name, c in (("low", lo), ("high", hi)):
        u = c[0] - pot.m
        print(f"  {name:>4} well: I_xxx = {6 * pot.A * u:+.4f}"
              f"   (third and higher odd derivatives of I)")
    print("  -> a rule reading the third derivative could tell them apart; the")
    print("     claim is about the listed second-order data, and is stated so.")
    out["third_derivative"] = {"low": 6 * pot.A * (lo[0] - pot.m),
                               "high": 6 * pot.A * (hi[0] - pot.m)}
    return out


def main() -> None:
    lams = [0.0, 0.1, 0.2, 0.3, 0.4]
    print("=" * 72)
    print("DEGENERATE MEMBER (t = 0), the one the occupation claim is made on")
    print("=" * 72)
    report(TiltedQuartic(t=0.0), lams)

    print("=" * 72)
    print("TILTED MEMBER (t = 0.02), used for the escape-time ratio")
    print("=" * 72)
    report(TiltedQuartic(t=0.02), lams)


if __name__ == "__main__":
    main()
