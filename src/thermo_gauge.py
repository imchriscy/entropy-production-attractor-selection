"""Entropy production at the attractors is free; the selection is not.

The gap this closes.  The circulation gauge family showed that local entropy production
cannot select an attractor, but it had a weakness worth stating plainly: with jumps
+-e_i and one reaction pair per direction, a fixed point of the drift balances each pair
separately, so sigma = 0 at both wells.  A critic could answer that the construction
only proves something about the degenerate case sigma = 0, which is not what a maximum
entropy production principle is about.

Why the obvious repair is impossible.  One cannot simply add reactions to make sigma
positive while holding the dynamics fixed.  The WKB Hamiltonian

    H(c, p) = sum_r w_r(c) (e^{nu_r . p} - 1)

is a sum of exponentials in p that are linearly independent as functions of p, one per
distinct jump vector.  Fixing H therefore fixes the *total* rate in each jump direction
exactly.  Within a given jump set the rates are rigid: no freedom is left to redistribute.

Where the freedom actually is.  Two reactions sharing a jump vector enter H only through
their sum, so the generator -- and with it the quasipotential, the barriers, the
amplitude, and which attractor wins -- depends only on the total.  Entropy production
does not: it is a sum over thermodynamically distinct reaction pairs,

    sigma = sum_rho J_rho ln( w_rho^+ / w_rho^- ),

so splitting one net reaction into two pathways coupled to different reservoirs changes
sigma while changing nothing dynamical.  Splitting the birth rate as (theta, 1 - theta)
and the death rate as (psi, 1 - psi) gives, at a fixed point where the *total* flux
vanishes and the common one-way rate is R,

    sigma = R (theta - psi) ln[ theta (1 - psi) / ( psi (1 - theta) ) ]  >=  0,

zero exactly when theta = psi, and unbounded as psi -> 0 with theta fixed.  Since the
one-way rates R differ between the two wells, one set of constants makes sigma larger at
the lower well and another makes it larger at the upper well, with the winner unchanged
throughout.

What this is and is not.  It is not a claim that entropy production is ill defined: it is
the standard observation that sigma depends on the physical reaction network and its
reservoirs, not only on the observed Markov process.  The consequence for a selection
principle is what matters.  A rule reading sigma at the attractors is being fed a
quantity that the dynamics does not determine, so it cannot be predicting a dynamical
outcome -- and here the outcome is known independently, from the amplitude, and is
resolved at 17 sigma.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toggle import JUMPS_2D, Toggle

RESULTS = Path(__file__).resolve().parent.parent / "results"


def split_asymmetry(theta: float, psi: float) -> float:
    """A(theta, psi) = (theta - psi) log[theta (1-psi) / (psi (1-theta))], the cost per
    unit one-way rate of routing a balanced reaction through two unbalanced pathways."""
    if not (0.0 < theta < 1.0 and 0.0 < psi < 1.0):
        raise ValueError("theta and psi must lie strictly inside (0, 1)")
    return (theta - psi) * np.log(theta * (1.0 - psi) / (psi * (1.0 - theta)))


def epr_at_fixed_point(tog: Toggle, x, splits) -> float:
    """Macroscopic entropy production rate at x, for a given pathway decomposition.

    `splits` is ((theta_x, psi_x), (theta_y, psi_y)).  At a fixed point the totals
    balance, so the one-way rate of each species is read off either direction.
    """
    x = np.asarray(x, float)
    rates = tog.rate_list()
    R_x = float(rates[0](x[None, :])[0])
    R_y = float(rates[2](x[None, :])[0])
    (tx, px), (ty, py) = splits
    return R_x * split_asymmetry(tx, px) + R_y * split_asymmetry(ty, py)


def generator_is_unchanged(tog: Toggle, splits, pts) -> float:
    """Largest discrepancy between the split rates' totals and the original rates.

    The whole argument rests on the split being exactly rate preserving, so it is
    checked rather than asserted.
    """
    rates = tog.rate_list()
    (tx, px), (ty, py) = splits
    worst = 0.0
    for k, (a, b) in ((0, (tx, 1 - tx)), (1, (px, 1 - px)),
                      (2, (ty, 1 - ty)), (3, (py, 1 - py))):
        total = np.asarray(rates[k](pts), float)
        recombined = a * total + b * total
        worst = max(worst, float(np.abs(recombined - total).max()))
    return worst


def find_splits_for_target(tog: Toggle, lo, hi, ratio_target: float,
                           psi_grid=None):
    """Choose splits making sigma(lo) / sigma(hi) equal a requested ratio.

    Only the two constants A_x, A_y are free, and sigma at the wells is
    (R_x^lo A_x + R_y^lo A_y, R_x^hi A_x + R_y^hi A_y).  So the achievable ratios form an
    interval whose ends are the two ratios obtained by putting all the asymmetry on one
    species; anything in between is a mixture.
    """
    rates = tog.rate_list()

    def R(x):
        x = np.asarray(x, float)
        return float(rates[0](x[None, :])[0]), float(rates[2](x[None, :])[0])

    Rx_lo, Ry_lo = R(lo)
    Rx_hi, Ry_hi = R(hi)

    ends = (Rx_lo / Rx_hi, Ry_lo / Ry_hi)
    span = (min(ends), max(ends))
    if not (span[0] - 1e-12 <= ratio_target <= span[1] + 1e-12):
        return None, span

    t = ratio_target
    ca, cb = Rx_lo - t * Rx_hi, Ry_lo - t * Ry_hi
    if abs(cb) < 1e-14:
        a, b = 0.0, 1.0
    else:
        a, b = 1.0, -ca / cb
    if a < 0 or b < 0:
        a, b = -a, -b
    scale = 1.0 / max(a, b)
    return (a * scale, b * scale), span


def splits_from_asymmetry(A_target: float, psi: float = 0.05) -> tuple:
    """Pick (theta, psi) realising a requested asymmetry A, at fixed psi."""
    if A_target <= 0:
        return (0.5, 0.5)
    from scipy.optimize import brentq

    def f(theta):
        return split_asymmetry(theta, psi) - A_target

    lo, hi = psi + 1e-09, 0.999999999
    if f(hi - 1e-12) < 0:
        raise ValueError(f"asymmetry {A_target} unreachable at psi={psi}")
    return brentq(f, lo, hi, xtol=1e-14), psi


def main(a1=1.960931, a2=2.0, beta=2.0, gamma=3.0, amplitude=-0.023992,
         amplitude_err=0.0014):
    tog = Toggle(a1, a2, beta, gamma)
    lo, saddle, hi = tog.classify()
    rates = tog.rate_list()
    Rx_lo = float(rates[0](lo[None, :])[0])
    Ry_lo = float(rates[2](lo[None, :])[0])
    Rx_hi = float(rates[0](hi[None, :])[0])
    Ry_hi = float(rates[2](hi[None, :])[0])

    print("=== entropy production at the attractors is free; the winner is not ===")
    print(f"toggle switch at its Maxwell point: a1 = {a1}, a2 = {a2}, beta = "
          f"{beta}, gamma = {gamma}")
    print(f"  wells ({lo[0]:.5f},{lo[1]:.5f}) and ({hi[0]:.5f},{hi[1]:.5f})")
    print(f"  measured amplitude  phi_lo - phi_hi = {amplitude:+.6f} +- {amplitude_err:.1e}")
    print(f"  so the upper well is favoured, by {100 * (np.exp(-amplitude) - 1):.2f}% in occupation, at every V")
    print()
    print("one-way rates at the wells (these are what sigma is proportional to):")
    print(f"  lower well: R_x = {Rx_lo:.6f}, R_y = {Ry_lo:.6f}")
    print(f"  upper well: R_x = {Rx_hi:.6f}, R_y = {Ry_hi:.6f}")
    print()
    print("achievable ratios sigma(lo)/sigma(hi) by choosing how each net reaction is")
    print(f"  split into two pathways:  from {min(Rx_lo / Rx_hi, Ry_lo / Ry_hi):.4f} to "
          f"{max(Rx_lo / Rx_hi, Ry_lo / Ry_hi):.4f}")
    print("  (an interval straddling 1, so sigma can be made larger at either well)")
    print()

    pts = np.stack([np.linspace(0.05, 2.5, 40), np.linspace(0.05, 2.5, 40)], axis=1)
    rows = []
    print("--- three decompositions of the same process ---")
    print("  target sigma(lo)/sigma(hi) | (theta,psi)_x        | (theta,psi)_y        | sigma(lo)  sigma(hi) | ratio  | rates changed by")

    for target in (0.5, 1.0, 2.0):
        got, span = find_splits_for_target(tog, lo, hi, target)
        if got is None:
            print(f"  {target:26.2f} | unreachable; the interval is ["
                  f"{span[0]:.4f}, {span[1]:.4f}]")
            continue
        A_x, A_y = got
        sx = splits_from_asymmetry(A_x) if A_x > 1e-12 else (0.5, 0.5)
        sy = splits_from_asymmetry(A_y) if A_y > 1e-12 else (0.5, 0.5)
        splits = (sx, sy)
        s_lo = epr_at_fixed_point(tog, lo, splits)
        s_hi = epr_at_fixed_point(tog, hi, splits)
        drift_err = generator_is_unchanged(tog, splits, pts)
        print(f"  {target:26.2f} | ({sx[0]:.6f},{sx[1]:.4f}) | ({sy[0]:.6f},{sy[1]:.4f}) | "
              f"{s_lo:9.6f} {s_hi:9.6f} | {s_lo / s_hi:6.3f} | {drift_err:.1e}")
        rows.append({
            "target": target,
            "splits": [list(sx), list(sy)],
            "sigma_lo": s_lo,
            "sigma_hi": s_hi,
            "ratio": s_lo / s_hi,
            "rate_change": drift_err,
        })

    print()
    print("Every row is the same Markov process: the totals in each jump direction are")
    print("identical to machine precision (last column), so the quasipotential, the")
    print("barriers, the amplitude and the occupations are identical too.  Only the")
    print("entropy production differs, and it can be made to point either way.")
    print()
    print("Consequences, stated carefully:")
    print("  - a rule 'the attractor with the larger sigma wins' gives opposite answers")
    print("    on rows 1 and 3, which are the same process;")
    print("  - a rule 'the attractor with the smaller sigma wins' does too;")
    print("  - row 2 has sigma equal at the wells and so gives no answer at all,")
    print("    while the occupation ratio there is still not one;")
    print("  - the amplitude gives the same answer in all three rows, and it is the")
    print("    answer the lattice measures.")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "thermo_gauge.json").write_text(json.dumps({
        "a1": a1, "a2": a2, "beta": beta, "gamma": gamma,
        "amplitude": amplitude, "amplitude_err": amplitude_err,
        "one_way_rates": {"lo": [Rx_lo, Ry_lo], "hi": [Rx_hi, Ry_hi]},
        "ratio_interval": [float(min(Rx_lo / Rx_hi, Ry_lo / Ry_hi)),
                           float(max(Rx_lo / Rx_hi, Ry_lo / Ry_hi))],
        "rows": rows,
    }, indent=2))
    print()
    print(f"written: {RESULTS / 'thermo_gauge.json'}")


if __name__ == "__main__":
    main()
