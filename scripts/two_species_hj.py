"""The depth difference of the two-species network, from the rates and not from a fit.

Why this script exists.  The depth difference was first estimated by fitting
log(P_lo/P_hi) = -V g + k to the exact lattice law at two volumes, 90 and 140, and
the answer came out 2.8e-11, which was read as exact degeneracy.  It is not.  Two
points and two parameters is an exactly determined system, so g is just the two-point
slope, and the lattice ratio is not monotone in V: it falls to a minimum near V = 110
and rises again, because the leading subasymptotic correction is large in this window.
The tuning had found the pair of volumes lying symmetrically about that minimum.
Fitting -Vg + k + m/V over six volumes instead gives g = -3.7e-4 with m = +4.4, and
the implied two-point bias m/(V1 V2) = +3.5e-4 accounts for the cancellation exactly.
Worse, over V in [70, 200] the data does not resolve g at all: g = 0 with three
subleading powers fits as well as any model with a depth term.  The lattice window
cannot separate the depth from the corrections, so it cannot certify degeneracy.

The quasipotential can.  g = I(lo) - I(hi) is a property of the rate functions with
no V in it, so solving H(c, grad I) = 0 in each basin and matching the two branches
at the saddle gives g directly.  Each branch is normalised to I(well) = 0, and
continuity at the saddle fixes the offset, so with I(lo) = 0,

    I(hi) = I_lo(S) - I_hi(S)   and   g = I(lo) - I(hi) = I_hi(S) - I_lo(S),

the difference of the two barriers, in the sign convention of the fit above.

Accuracy.  On the toggle switch, whose degeneracy was located independently from
seven lattice volumes with error bars, the same construction returns a barrier
difference that plateaus at 5e-5 as the polynomial degree rises (results of
hj_from_rates.json: 1.0e-4 at degree 8, 5.1e-5 at degree 9, stable to 4e-6 across
three grid resolutions).  That 5e-5 is the method's own floor and is taken here as
the uncertainty on g.  It is about eight times finer than the lattice window
manages, and it is not zero: no method in this project can certify exact degeneracy,
and the paper should claim a bound rather than an equality.

The basin labelling is done with the integrator of two_species_occupation rather than
the one inside toggle_hj.  That one takes fixed steps of 0.02 and this network has a
Jacobian eigenvalue near -85 at the low well, where an explicit step that long is
unstable.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from instanton import JumpHamiltonian, hessian_at_fixed_point  # noqa: E402
from toggle import JUMPS_2D  # noqa: E402
from toggle_hj import solve_hj_branch  # noqa: E402
from two_species_crn import SWITCH_REACTIONS, TwoSpeciesCRN  # noqa: E402
from two_species_occupation import flow_to_well, rate_callables  # noqa: E402

KNOB = 3
GRID = np.linspace(0.1, 2.6, 9)
DEGREES = (6, 7, 8, 9)
N_GRID = 30
METHOD_FLOOR = 5.0e-05        # the toggle's plateau, used as the error bar on g


class CRNAsToggle:
    """A TwoSpeciesCRN behind the small interface toggle_hj asks for.

    Only three things are wanted: the four jump rates in the order of JUMPS_2D, the
    drift, and four floats to key a collocation cache with.  Nothing about the
    Hill-function form of the toggle is used by the solver itself.
    """

    def __init__(self, crn: TwoSpeciesCRN, tag: float = 0.0):
        self.crn = crn
        self.a1, self.a2, self.beta, self.gamma = float(tag), 0.0, 0.0, 0.0

    def rate_list(self):
        return rate_callables(self.crn)

    def drift(self, c):
        return self.crn.drift(np.atleast_2d(np.asarray(c, float)))


def with_knob(kf: float) -> TwoSpeciesCRN:
    rs = list(SWITCH_REACTIONS)
    rs[KNOB] = replace(rs[KNOB], kf=kf)
    return TwoSpeciesCRN(tuple(rs))


def collocation(crn: TwoSpeciesCRN, well, saddle, other, n: int = N_GRID,
                pad: float = 0.1) -> np.ndarray:
    lo = np.maximum(np.minimum.reduce([well, saddle, other]) - pad, 0.02)
    hi = np.maximum.reduce([well, saddle, other]) + pad
    gx, gy = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    pts = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
    return pts[flow_to_well(pts, crn, [np.asarray(well, float),
                                       np.asarray(other, float)]) == 0]


def barriers(crn: TwoSpeciesCRN, degree: int, wells=None, verbose: bool = False):
    """I(S) measured from each well, and the depth difference between them."""
    lo, saddle, hi = crn.wells_and_saddle(grid=GRID) if wells is None else wells
    tog = CRNAsToggle(crn)
    ham = JumpHamiltonian(JUMPS_2D, tog.rate_list())
    Z_saddle = hessian_at_fixed_point(ham, saddle)
    rec = {}
    for tag, well, other in (("lo", lo, hi), ("hi", hi, lo)):
        pts = collocation(crn, well, saddle, other)
        field, coef, info = solve_hj_branch(tog, well, saddle, other, degree=degree,
                                            pin_saddle=True, pts=pts)
        b = float(field.value(coef, np.asarray(saddle, float)[None, :])[0]
                  - field.value(coef, np.asarray(well, float)[None, :])[0])
        Hs = field.hess(coef, np.asarray(saddle, float)[None, :])[0]
        rec[tag] = {"barrier": b, "n_points": info["n_points"],
                    "hj_rms_relative": info["hj_rms_relative"],
                    "hess_err_at_well": info["hess_err_at_well"],
                    "hess_err_at_saddle": float(np.abs(Hs - Z_saddle).max())}
        if verbose:
            print(f"    branch {tag}: {info['n_points']:4d} points, HJ rms rel "
                  f"{info['hj_rms_relative']:.2e}, I(S) = {b:.8f}, Hess err at S "
                  f"{rec[tag]['hess_err_at_saddle']:.1e}")
    rec["g"] = rec["hi"]["barrier"] - rec["lo"]["barrier"]
    return rec


def g_of(crn: TwoSpeciesCRN, degree: int = DEGREES[-1], wells=None) -> float:
    return barriers(crn, degree, wells=wells)["g"]


def main() -> None:
    stored = json.loads((ROOT / "results" / "two_species_degeneracy.json").read_text())
    kf0 = stored["kf_star"]
    crn = with_knob(kf0)
    lo, saddle, hi = crn.wells_and_saddle(grid=GRID)
    print("=== the depth difference from the rate functions ===")
    print(f"knob = reaction {KNOB}, kf = {kf0:.8f}")
    print(f"wells ({lo[0]:.5f},{lo[1]:.5f}) / ({hi[0]:.5f},{hi[1]:.5f}), "
          f"saddle ({saddle[0]:.5f},{saddle[1]:.5f})\n")
    print("the constant tuned on the two-point lattice fit, which reported g = "
          f"{stored['g_star']:.2e}:")

    out = {"kf_before": kf0, "g_star_claimed": stored["g_star"],
           "method_floor": METHOD_FLOOR, "before": {}, "after": {}}
    gs = []
    for d in DEGREES:
        rec = barriers(crn, d, wells=(lo, saddle, hi), verbose=True)
        gs.append(rec["g"])
        print(f"  degree {d}: barriers {rec['lo']['barrier']:.8f} / "
              f"{rec['hi']['barrier']:.8f}   g = {rec['g']:+.3e}")
        out["before"][str(d)] = rec
    g0 = gs[-1]
    print(f"\n  spread over degrees {DEGREES}: {np.ptp(gs):.2e}")
    print(f"  g at the highest degree: {g0:+.4e}"
          f"   (the lattice window could only say |g| < 4e-4)")

    # Retune.  The screening of all twelve constants gave dg/dlog k = -0.40 for this
    # one; one Newton step on that slope is enough to land inside the method's floor,
    # and unlike the lattice version each evaluation costs seconds, not minutes.
    print("\n=== retuning against the quasipotential ===")
    kf = kf0
    for step in range(4):
        if abs(g0) < 0.2 * METHOD_FLOOR:
            break
        slope = -0.40
        kf = kf * float(np.exp(-g0 / slope))
        crn = with_knob(kf)
        try:
            wells = crn.wells_and_saddle(grid=GRID)
        except ValueError:
            print("  left the bistable region; keeping the previous constant")
            kf = out.get("kf_after", kf0)
            break
        g0 = g_of(crn, wells=wells)
        print(f"  step {step + 1}: kf = {kf:.8f}  ->  g = {g0:+.4e}")
        out["kf_after"] = kf

    kf_final = out.get("kf_after", kf0)
    crn = with_knob(kf_final)
    wells = crn.wells_and_saddle(grid=GRID)
    lo, saddle, hi = wells
    print(f"\nfinal constant kf = {kf_final:.8f}")
    print(f"wells ({lo[0]:.5f},{lo[1]:.5f}) / ({hi[0]:.5f},{hi[1]:.5f}), "
          f"saddle ({saddle[0]:.5f},{saddle[1]:.5f})")
    gs = []
    for d in DEGREES:
        rec = barriers(crn, d, wells=wells, verbose=True)
        gs.append(rec["g"])
        print(f"  degree {d}: barriers {rec['lo']['barrier']:.8f} / "
              f"{rec['hi']['barrier']:.8f}   g = {rec['g']:+.3e}")
        out["after"][str(d)] = rec

    g = gs[-1]
    unc = max(float(np.ptp(gs)), METHOD_FLOOR)
    bound = abs(g) + unc
    out.update({"kf_final": kf_final, "g": g, "g_spread_over_degrees": float(np.ptp(gs)),
                "g_uncertainty": unc, "g_bound": bound,
                "wells": [lo.tolist(), saddle.tolist(), hi.tolist()],
                "barriers": [gs and out["after"][str(DEGREES[-1])]["lo"]["barrier"],
                             out["after"][str(DEGREES[-1])]["hi"]["barrier"]],
                "ldb": crn.check_local_detailed_balance()})
    print(f"\ng = {g:+.4e}, spread over degrees {np.ptp(gs):.1e}, "
          f"method floor {METHOD_FLOOR:.0e}")
    print(f"so |g| < {bound:.1e}: at V = 200 the depth term is at most "
          f"{200 * bound:.4f}")
    print(f"local detailed balance still holds to {out['ldb']:.1e}")

    path = ROOT / "results" / "two_species_hj.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
