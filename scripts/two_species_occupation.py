"""The gauge moves entropy production and leaves the stationary law where it was.

Two things are checked on the network of `two_species_crn`, both on a lattice
rather than by an argument.  First that splitting the reactions between fuels
leaves the exact stationary law of the master equation elementwise unchanged, so
the occupations really are the same object and not merely similar numbers.
Second what the occupation ratio is, so that the paper can say which well wins
while sigma is being pointed at either.

Known limitation, recorded rather than hidden.  The constants were optimised for
the cost of flipping sigma's verdict and for nothing else, and the network they
give has its low well at x = 0.02, a couple of molecules at these volumes and
hard against the axis, and two wells whose depths are nowhere near equal.  The
box therefore leaks and one basin carries no representable mass, so the occupation
ratio printed below is not yet a presentable number.  Fixing it needs a second
design pass with the wells held away from the axes and one constant left free to
tune to degeneracy, in the way a1 was tuned on the toggle.  None of that touches
the entropy production half of the statement, which is what carries the argument
and is exact.

The splits used are the two the design script identified: one whose affinity is
just enough to put sigma_lo/sigma_hi near a quarter, and one that puts it near
twenty.  A maximum entropy production rule reads those two rows and names
opposite wells; the lattice reads them and cannot tell them apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from jump_process import LatticeJumpProcess  # noqa: E402
from two_species_crn import SWITCH_WELLS, TwoSpeciesCRN  # noqa: E402

VS = (90.0, 140.0, 200.0)
BOX_C = np.array([1.9, 3.3])       # concentrations the lattice must reach
MASS_FLOOR = 1e-14                 # sites below this are not worth flowing


def rate_callables(crn: TwoSpeciesCRN):
    """The four jump rates as functions of an (n, 2) array of concentrations."""
    def make(i):
        def f(c):
            c = np.atleast_2d(np.asarray(c, float))
            return np.asarray(crn.totals(c[:, 0], c[:, 1])[i], float)
        return f
    return [make(0), make(1), make(2), make(3)]


def lattice(crn: TwoSpeciesCRN, V: float) -> LatticeJumpProcess:
    jumps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    return LatticeJumpProcess(jumps=jumps, rates=rate_callables(crn),
                              box=np.round(BOX_C * V).astype(int))


def flow_to_well(c0: np.ndarray, crn: TwoSpeciesCRN, wells,
                 T: float = 6.0, dt: float = 0.004) -> np.ndarray:
    """Index of the well each starting point drifts to, by RK4 on the drift.

    The step is small because the low well has a Jacobian eigenvalue near -85;
    an explicit integrator needs dt well under 1/85 to stay stable there.
    """
    c = np.array(c0, float)
    f = crn.drift
    for _ in range(int(round(T / dt))):
        k1 = f(c)
        k2 = f(np.maximum(c + 0.5 * dt * k1, 0.0))
        k3 = f(np.maximum(c + 0.5 * dt * k2, 0.0))
        k4 = f(np.maximum(c + dt * k3, 0.0))
        c = np.maximum(c + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
    d = np.stack([np.linalg.norm(c - w, axis=1) for w in wells], axis=1)
    return np.argmin(d, axis=1)


def solve(crn: TwoSpeciesCRN, V: float, wells):
    lat = lattice(crn, V)
    pi, boundary_mass = lat.stationary(V)
    coords = lat.coords()
    c = coords / V

    heavy = pi > MASS_FLOOR * pi.max()
    which = np.full(pi.size, -1)
    which[heavy] = flow_to_well(c[heavy], crn, wells)
    mass = [float(pi[which == i].sum()) for i in range(len(wells))]
    stranded = float(pi[(which == -1)].sum())
    if min(mass) <= 0.0:
        # Not a failure of the solve: at these volumes one well is so much
        # deeper that the other carries no representable mass at all.
        return {"V": V, "n_states": int(pi.size),
                "boundary_mass": float(boundary_mass), "basin_mass": mass,
                "stranded": stranded, "log_basin_ratio": float("inf"),
                "peaks": None, "log_peak_ratio": None}, pi

    peaks = [float(pi[lat.index(np.round(np.asarray(w) * V).astype(int)[None, :])][0])
             for w in wells]
    return {"V": V, "n_states": int(pi.size), "boundary_mass": float(boundary_mass),
            "basin_mass": mass, "stranded": stranded,
            "log_basin_ratio": float(np.log(mass[0] / mass[1])),
            "peaks": peaks,
            "log_peak_ratio": float(np.log(peaks[0] / peaks[1]))}, pi


def affinity_of(psi: float, theta: float | None = None) -> float:
    th = 1.0 - psi if theta is None else theta
    return float((th - psi) * np.log(th * (1 - psi) / (psi * (1 - th))))


def psi_for(target_A: float) -> float:
    return float(brentq(lambda p: affinity_of(p) - target_A, 1e-14, 0.4999999))


def loaded(crn: TwoSpeciesCRN, species: str, A: float) -> TwoSpeciesCRN:
    psi = psi_for(A)
    return crn.split([(1.0 - psi, psi) if r.species == species else (0.5, 0.5)
                      for r in crn.reactions])


def main() -> None:
    crn = TwoSpeciesCRN()
    lo, saddle, hi = SWITCH_WELLS
    wells = (lo, hi)

    # The two rows a maximum entropy production rule would disagree about.
    rows = {"unsplit": crn,
            "loaded on X": loaded(crn, "x", 3.0),
            "loaded on Y": loaded(crn, "y", 3.0)}
    print("entropy production at the two wells, and what the rule would say:")
    for name, net in rows.items():
        s_lo, s_hi = net.entropy_production(lo), net.entropy_production(hi)
        verdict = "low" if s_lo > s_hi else "high"
        print(f"  {name:<12} sigma_lo {s_lo:10.4f}  sigma_hi {s_hi:10.4f}"
              f"  ratio {s_lo / s_hi:8.4f}   MaxEPP names the {verdict} well")
        if name != "unsplit":
            print(f"  {'':<12} rates agree with the unsplit network to"
                  f" {net.totals_differ_from(crn):.2e},"
                  f" local detailed balance to {net.check_local_detailed_balance():.2e}")

    print("\nexact stationary law on the lattice:")
    out = {"rows": {}, "invariance": {}}
    for V in VS:
        base, pi_base = solve(crn, V, wells)
        if base["peaks"] is None:
            print(f"  V={V:5.0f}  {base['n_states']:7d} states"
                  f"  edge mass {base['boundary_mass']:.1e}"
                  f"  one basin carries no representable mass:"
                  f" {base['basin_mass'][0]:.3e} against {base['basin_mass'][1]:.3e}")
        else:
            print(f"  V={V:5.0f}  {base['n_states']:7d} states"
                  f"  edge mass {base['boundary_mass']:.1e}"
                  f"  log basin ratio {base['log_basin_ratio']:+.6f}"
                  f"  log peak ratio {base['log_peak_ratio']:+.6f}"
                  f"  stranded {base['stranded']:.1e}")
        out["rows"][f"{V:.0f}"] = base
        # The invariance is a statement about the generator, and that is where
        # it should be checked.  Comparing two independent sparse solves is a
        # worse test: the matrices differ at 1e-13 but a lattice this stiff has
        # a large condition number, so the solutions separate by far more than
        # that for reasons that have nothing to do with the physics.
        L_base = lattice(crn, V).generator(V)
        worst_L, worst_res = 0.0, 0.0
        for name, net in rows.items():
            if name == "unsplit":
                continue
            L_split = lattice(net, V).generator(V)
            worst_L = max(worst_L, float(abs(L_split - L_base).max()))
        worst_res = float(np.abs(L_base.T @ pi_base).max())
        out["invariance"][f"{V:.0f}"] = {"generator_gap": worst_L,
                                        "solve_residual": worst_res}
        print(f"  {'':10} generators agree entrywise to {worst_L:.2e};"
              f" the solve satisfies L^T pi = 0 to {worst_res:.2e}")

    path = ROOT / "results" / "two_species_occupation.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
