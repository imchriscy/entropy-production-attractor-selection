"""What the other propensity convention does to the equal-depth family.

The reactions of the Schloegl realisation are elementary, so the network's own
stochastic propensities are falling factorials, m(m-1)/V rather than V (m/V)^2.
That agrees with the density-dependent chain to leading order and differs from it
at O(V^0) -- which is the order of phi, and therefore the order this paper is
about.  Ignoring the distinction is the one defect in the manuscript that changes
a table rather than a sentence, so it is computed here rather than asserted.

Three things are established, in increasing order of usefulness.

First, the shift is an integral: expanding log[R+(m-1)/R-(m)] in 1/V and summing
over the O(V) steps between the wells leaves

    dphi = int_{r1}^{r3} [ F2 c / W+(c) - 3 B2 c^2 / W-(c) ] dc.

Second, that integral is elementary, and better than elementary: the integrand is
rational, F2 c / W+ integrates to (1/2) log W+, and 3 B2 c^2 / W- = 3 B2 c /
(B0 + B2 c^2) integrates to (3/2) log(W-/c).  Evaluating at the endpoints and
using the fact that r1 and r3 are *fixed points*, where W+ = W- = W, the two
logarithms collapse to

    dphi = (3/2) log(r3/r1) - log[W(r3)/W(r1)],

with no integral left at all.  So the closed-form character of the one-species
counter-example survives the correction; it just acquires one more term.

Third, the direction.  Every member's occupation ratio moves *away* from unity,
by nearly a factor of two on the deepest-barrier member, while sigma is a
macroscopic quantity and does not move.  The criterion is therefore wrong on this
network under either convention, and wrong by more under the stricter one, which
is why the manuscript quotes the density-dependent chain as the conservative
choice.

The wider point is the one worth keeping: two processes agreeing in deterministic
limit, quasipotential and entropy production differ in occupation by a factor of
two.  The escape prefactor is not a functional of the macroscopic rate law.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from schlogl_crn import maxwell_point  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FRACS = (0.25, 0.30, 0.35, 0.40, 0.45)
SHIFT_FRACS = (0.30, 0.35, 0.40)


def totals(sch):
    t = sch.totals
    return t["F0"], t["B0"], t["F2"], t["B2"]


def shift_by_quadrature(sch) -> float:
    """dphi as the 1/V-expansion integral, evaluated numerically."""
    r1, _, r3 = sch.roots
    F0, B0, F2, B2 = totals(sch)
    wp = lambda c: F0 + F2 * c ** 2                              # noqa: E731
    wm = lambda c: B0 * c + B2 * c ** 3                          # noqa: E731
    return quad(lambda c: F2 * c / wp(c) - 3.0 * B2 * c ** 2 / wm(c),
                r1, r3, limit=400)[0]


def shift_closed_form(sch) -> float:
    """dphi = (3/2) log(r3/r1) - log[W(r3)/W(r1)]; exact, no quadrature."""
    r1, _, r3 = sch.roots
    F0, _, F2, _ = totals(sch)
    w = lambda c: F0 + F2 * c ** 2                               # noqa: E731
    return 1.5 * np.log(r3 / r1) - np.log(w(r3) / w(r1))


def exact_chain_ratio(sch, V: float, mass_action: bool) -> float:
    """Occupation ratio of the exact chain under either convention."""
    r1, r2, r3 = sch.roots
    F0, B0, F2, B2 = totals(sch)
    n = np.arange(int(round(3.0 * r3 * V)) + 1, dtype=float)
    if mass_action:
        rp = F0 * V + F2 * n * (n - 1.0) / V
        rm = B0 * n + B2 * n * (n - 1.0) * (n - 2.0) / V ** 2
    else:
        c = n / V
        rp = V * (F0 + F2 * c ** 2)
        rm = V * (B0 * c + B2 * c ** 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.log(rp[:-1]) - np.log(rm[1:])
    step = np.nan_to_num(step, neginf=-1.0e300)
    lp = np.concatenate([[0.0], np.cumsum(step)])
    lp -= lp.max()
    pi = np.exp(lp)
    pi /= pi.sum()
    return float(pi[n < r2 * V].sum() / pi[n >= r2 * V].sum())


def extrapolate(sch, mass_action: bool,
                Vs=(400.0, 800.0, 1600.0, 3200.0, 6400.0)) -> float:
    """Richardson extrapolation of the exact chain to V -> infinity."""
    Vs = np.asarray(Vs, float)
    vals = np.array([exact_chain_ratio(sch, V, mass_action) for V in Vs])
    A = np.stack([np.ones_like(Vs), 1.0 / Vs, 1.0 / Vs ** 2], axis=1)
    coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
    return float(coef[0])


def main() -> None:
    members = []
    for frac in FRACS:
        sch = maxwell_point(frac)
        quadr = shift_by_quadrature(sch)
        closed = shift_closed_form(sch)
        base = sch.occupation_ratio()
        predicted = base * np.exp(closed)
        # The deepest members have barriers too large for a lattice at these
        # volumes; extrapolate only where the exact chain is meaningful.
        chain = extrapolate(sch, True) if frac >= 0.40 else None
        members.append({
            "frac": frac,
            "roots": list(sch.roots),
            "shift_quadrature": quadr,
            "shift_closed_form": closed,
            "shift_relative_gap": abs(quadr - closed) / abs(quadr),
            "occupation_density_dependent": base,
            "occupation_mass_action": predicted,
            "factor": float(np.exp(closed)),
            "occupation_mass_action_chain": chain,
        })
        print(f"frac {frac:.2f}: dphi {closed:+.8f} "
              f"(quad {quadr:+.8f}, gap {abs(quadr-closed)/abs(quadr):.1e})  "
              f"{base:9.5f} -> {predicted:9.5f}  x{np.exp(closed):.4f}")

    shift = json.loads((RESULTS / "transition_shift.json").read_text())
    coefficients = []
    for m in shift["members"]:
        sch = maxwell_point(m["frac"])
        dphi = shift_closed_form(sch)
        gp = m["g_prime"]
        now = np.log(sch.occupation_ratio()) / gp
        coefficients.append({
            "frac": m["frac"],
            "coefficient_density_dependent": now,
            "coefficient_mass_action": (np.log(sch.occupation_ratio()) + dphi) / gp,
        })
        print(f"shift coefficient at frac {m['frac']:.2f}: "
              f"{now:.6f} -> {coefficients[-1]['coefficient_mass_action']:.6f}")

    out = {"members": members, "shift_coefficients": coefficients}
    (RESULTS / "mass_action_shift.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {RESULTS / 'mass_action_shift.json'}")


if __name__ == "__main__":
    main()
