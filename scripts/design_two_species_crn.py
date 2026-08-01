"""Design a reaction list on which the entropy production verdict is cheap to flip.

The obstruction found by hand.  Splitting a reaction between two fuels can only
raise sigma, never lower it, so the reachable values at the two wells are

    sigma_s = B_s + Rx_s Ax + Ry_s Ay,     Ax, Ay >= 0,

with B the baseline of the unsplit network and R the one-way rate of each
species' reactions.  The ratio starts at B_lo/B_hi and moves toward Rx_lo/Rx_hi
or Ry_lo/Ry_hi.  Crossing unity therefore costs an affinity

    A* = (B_lo - B_hi) / (R_hi - R_lo)

per turnover, and on hand-picked constants that came out near 70 kT: payable by
a cell in principle, but an uncomfortable thing to put in a paper.  The quantity
is small when the baseline is nearly symmetric between the wells and the one-way
rate is very asymmetric, and those pull against each other, which is why it is
worth optimising rather than guessing.

What is being searched.  Six reversible mass-action reactions, three moving each
species, with the rate constants free.  Bistability, the opposite ordering of the
two wells in x and y, and a non-symmetric drift Jacobian are constraints; A* is
the objective.  Local detailed balance needs no constraint because it holds for
any positive constants, which is the whole point of building from a reaction
list.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from two_species_crn import Reaction, TwoSpeciesCRN  # noqa: E402

#: (species, p, q) of the six reactions; the twelve rate constants are the search
#: variables, in log10.
TEMPLATE = (
    ("x", 2, 0),   # A  + 2X <=> 3X        autocatalysis in X
    ("x", 0, 0),   # B  <=> X              plain supply of X
    ("x", 0, 1),   # C  + Y <=> X + Y      removal of X accelerated by Y
    ("y", 0, 2),   # A' + 2Y <=> 3Y        autocatalysis in Y
    ("y", 0, 0),   # B' <=> Y              plain supply of Y
    ("y", 1, 0),   # C' + X <=> Y + X      removal of Y accelerated by X
)
BOUNDS = [(-1.5, 2.0)] * (2 * len(TEMPLATE))

#: Starts for the fixed-point solve.  Coarse on purpose: the objective is
#: evaluated tens of thousands of times, and a missed root only costs a
#: rejected candidate.
COARSE = np.linspace(0.08, 3.6, 6)

#: Constraints the first pass did not impose, and paid for.  Optimising the
#: flipping cost alone put the low well at x = 0.02, one or two molecules at any
#: volume a sparse solve can reach and hard against the axis, with the two wells
#: nowhere near equally deep; the lattice then leaked a third of its mass and one
#: basin held nothing representable.  So the wells are now required to sit inside
#: a modest box, the saddle to be slow, which is what keeps V times the barrier
#: small enough to resolve both wells at once, and the wells themselves not to be
#: so stiff that the drift cannot be integrated explicitly.
WELL_BOX = (0.25, 3.0)
MU_MAX = 0.6
LAMBDA_MAX = 8.0


def assemble(logk) -> TwoSpeciesCRN:
    k = 10.0 ** np.asarray(logk, float)
    return TwoSpeciesCRN(tuple(
        Reaction(kf=float(k[2 * i]), kb=float(k[2 * i + 1]), species=s, p=p, q=q)
        for i, (s, p, q) in enumerate(TEMPLATE)))


def score(crn: TwoSpeciesCRN) -> tuple[float, dict | None]:
    """Objective, plus the diagnostics when the constraints are met."""
    try:
        lo, saddle, hi = crn.wells_and_saddle(grid=COARSE)
    except Exception:
        return 1e4, None
    corners = np.concatenate([lo, hi])
    if corners.min() < WELL_BOX[0] or corners.max() > WELL_BOX[1]:
        return 3e3 + max(WELL_BOX[0] - corners.min(), 0.0) \
            + max(corners.max() - WELL_BOX[1], 0.0), None

    stiff = max(abs(np.linalg.eigvals(crn.jacobian(c)).real).max() for c in (lo, hi))
    if stiff > LAMBDA_MAX:
        return 2e3 + (stiff - LAMBDA_MAX) / 100.0, None

    mu_u = float(np.linalg.eigvals(crn.jacobian(saddle)).real.max())
    if mu_u > MU_MAX:
        return 1.5e3 + (mu_u - MU_MAX), None

    sep_x, sep_y = hi[0] / lo[0], lo[1] / hi[1]
    B_lo, B_hi = crn.entropy_production(lo), crn.entropy_production(hi)
    wxp_lo, _, wyp_lo, _ = crn.totals(lo[0], lo[1])
    wxp_hi, _, wyp_hi, _ = crn.totals(hi[0], hi[1])
    R = {"x": (float(wxp_lo), float(wxp_hi)), "y": (float(wyp_lo), float(wyp_hi))}

    costs = {}
    for s, (r_lo, r_hi) in R.items():
        num, den = B_lo - B_hi, r_hi - r_lo
        if num * den > 0:                       # same sign: unity is reachable
            costs[s] = abs(num / den)
    if not costs:
        return 8e2, None
    best = min(costs.values())
    return best, {"lo": lo.tolist(), "saddle": saddle.tolist(), "hi": hi.tolist(),
                  "separation": [sep_x, sep_y], "mu_u": mu_u, "stiffness": stiff,
                  "vorticity": [crn.vorticity(lo), crn.vorticity(hi)],
                  "baseline": [B_lo, B_hi], "baseline_ratio": B_lo / B_hi,
                  "one_way": R,
                  "limits": {s: R[s][0] / R[s][1] for s in R},
                  "A_star": {s: costs.get(s, float("inf")) for s in R},
                  "A_star_best": best,
                  "ldb": crn.check_local_detailed_balance()}


def objective(logk) -> float:
    try:
        return score(assemble(logk))[0]
    except Exception:
        return 1e5


def main() -> None:
    result = differential_evolution(
        objective, BOUNDS, seed=20260729, maxiter=70, popsize=14,
        tol=1e-8, mutation=(0.4, 1.2), recombination=0.85, polish=False,
        updating="deferred", workers=-1, disp=True)

    crn = assemble(result.x)
    cost, info = score(crn)
    print(f"\nbest objective {cost:.3f}")
    if info is None:
        print("no feasible network found")
        return

    print(f"  wells        {np.round(info['lo'], 4)} and {np.round(info['hi'], 4)}")
    print(f"  separation   x {info['separation'][0]:.2f}x,"
          f" y {info['separation'][1]:.2f}x, ordered oppositely")
    print(f"  vorticity    {info['vorticity'][0]:+.3f} {info['vorticity'][1]:+.3f}")
    print(f"  saddle rate  mu_u {info['mu_u']:.4f};"
          f" stiffest well eigenvalue {info['stiffness']:.3f}")
    print(f"  baseline sigma ratio {info['baseline_ratio']:.4f}")
    print(f"  limits       x {info['limits']['x']:.4f}   y {info['limits']['y']:.4f}")
    print(f"  A* to cross unity    {info['A_star_best']:.3f} kT per turnover")
    print(f"  local detailed balance holds to {info['ldb']:.2e}")
    print("\n  reactions (kf, kb, species, p, q):")
    for r in crn.reactions:
        print(f"    {r.kf:10.5f} {r.kb:10.5f}   {r.species}  p={r.p} q={r.q}"
              f"   mu={r.mu:+.4f}")

    out = {"logk": list(map(float, result.x)),
           "constants": [[r.kf, r.kb, r.species, r.p, r.q] for r in crn.reactions],
           **info}
    (ROOT / "results" / "two_species_crn_design2.json").write_text(
        json.dumps(out, indent=1) + "\n")
    print(f"\nwritten: {ROOT / 'results' / 'two_species_crn_design2.json'}")


if __name__ == "__main__":
    main()
