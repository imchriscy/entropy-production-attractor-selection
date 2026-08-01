"""What the entropy production along a switching path is, and what it is not.

Cook and Endres [J. Chem. Phys. 152, 054108 (2020)] retire the steady-state criterion
of Endres 2017 and move the principle onto the switching path.  Their Eq. (8) defines
the path entropy production as the difference of the forward and time-reversed
Freidlin-Wentzell actions,

    Delta S^L_{A->B} = Omega ( A_reverse - A_forward ) = 2 Omega Int xdot D^-1 f dt,

and their Fig. 3(b) reports that the difference of minimum actions predicts the log
occupation ratio with correlation 0.95 to 0.97, drawn against a dashed line of perfect
correspondence.  Three distinct quantities are treated as one there.  This script
separates them on the Schlogl model, which is one of the two models they use.

(1) The Langevin form 2 Int f/(w+ + w-) dc is built from the drift and the diffusion.
    Both are sums over jump directions, so the reaction splitting of the thermodynamic
    gauge leaves it exactly where it was: it is a function of the generator, not of
    the thermodynamics.

(2) On a chain with one reversible reaction, local detailed balance gives
    log(w+/w-) = -I' exactly, and along the instanton the tilted rates are the
    original pair exchanged, so b = w- - w+ and

        Delta S_medium = Int (-p) dc = -Delta I

    identically.  The path entropy production *is* the quasipotential difference.  It
    cannot be evidence about which well is deeper: this is the circularity of the
    extensive criterion of Endres 2017, moved onto the path.

(3) On a network with several channels the identity fails, and it fails by diverging.
    At a fixed point the total rates balance, w+ = w-, so p = 0 and the action has no
    contribution from the time spent there.  The individual channels do not balance,
    so the medium entropy production keeps accumulating at rate

        sigma(c*) = sum_r (w_r^+ - w_r^-) log(w_r^+/w_r^-) > 0,

    which is exactly the steady-state entropy production of Endres 2017.  Since
    b vanishes linearly at c*, the path entropy production diverges logarithmically at
    each end of the instanton with coefficient sigma(c*)/|b'(c*)|.  The quantity Cook
    and Endres retire reappears as the divergent part of the quantity they promote,
    and the Langevin formula drops it silently.

What is left after the divergence is subtracted is the action, which by (2) is the
quasipotential and nothing more.  So on this family the path criterion has the same
two failure modes as the steady-state one: the part that is finite is circular, and
the part that is thermodynamic is not a function of the observable process.

The closing number is their Fig. 3(b).  On the Maxwell family the two barriers are
equal by construction, so the action difference between the two switching directions
vanishes and the correspondence predicts equal occupation.  The exact chains give up
to a factor of thirteen on the members tabulated here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from schlogl_crn import Schlogl, SchloglCRN, maxwell_point  # noqa: E402

FRACS = (0.25, 0.30, 0.35, 0.40, 0.45)
SHARES = (1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9, 1 - 1e-2, 1 - 1e-4, 1 - 1e-6)
EPS = (1e-2, 1e-3, 1e-4, 1e-5)        # endpoint cutoffs, as a fraction of the span
QUAD = {"limit": 400, "epsabs": 1e-13, "epsrel": 1e-13}


def action_change(proc: Schlogl, a: float, b: float) -> float:
    """I(b) - I(a), by quadrature of I' = -log(w+/w-)."""
    return -quad(lambda c: proc.log_rate_ratio(c), a, b, **QUAD)[0]


def langevin_entropy(proc: Schlogl, a: float, b: float) -> float:
    """2 Int f/(w+ + w-) dc: the Langevin form of Cook-Endres Eq. (8)."""
    def integrand(c):
        wp, wm = proc.birth_death(c)
        return 2.0 * (wp - wm) / (wp + wm)
    return quad(integrand, a, b, **QUAD)[0]


def medium_rate(crn: SchloglCRN, c: float) -> float:
    """Medium entropy production per unit time at c, on the instanton.

    The instanton carries p = I', so channel r runs at w_r^+ e^p and w_r^- e^-p and
    dissipates against its own affinity log(w_r^+/w_r^-).  At a fixed point p = 0 and
    this reduces to the steady-state entropy production.
    """
    wp, wm = crn.process.birth_death(c)
    ep, em = wm / wp, wp / wm
    s = 0.0
    for kf, kb, q in crn.channels():
        rp, rm = kf * c ** q, kb * c ** (q + 1)
        s += (rp * ep - rm * em) * np.log(rp / rm)
    return float(s)


def medium_entropy(crn: SchloglCRN, a: float, b: float,
                   eps: float) -> float:
    """Path medium entropy production, with both endpoints cut back by eps*(b - a)."""
    span = b - a
    lo, hi = a + eps * span, b - eps * span

    def integrand(c):
        wp, wm = crn.process.birth_death(c)
        return medium_rate(crn, c) / (wm - wp)

    return quad(integrand, lo, hi, **QUAD)[0]


def b_slope(proc: Schlogl, c: float) -> float:
    """d/dc of the instanton velocity b = w- - w+, which is -F'(c)."""
    return -proc.drift_slope(c)


def divergence_coefficient(crn: SchloglCRN, c: float) -> float:
    """sigma(c*)/|b'(c*)|: the coefficient of the logarithmic divergence."""
    return abs(crn.entropy_production(c) / b_slope(crn.process, c))


def drift_jacobian(net, c, h: float = 1e-06) -> np.ndarray:
    J = np.zeros((2, 2))
    for k in range(2):
        cp, cm = np.array(c, float), np.array(c, float)
        cp[k] += h
        cm[k] -= h
        J[:, k] = (net.drift(cp[None, :])[0] - net.drift(cm[None, :])[0]) / (2.0 * h)
    return J


def two_dimensional_check() -> dict:
    """The divergence is not an artefact of one dimension.

    Nothing global is needed.  Near a fixed point the instanton leaves along an
    eigendirection at rate lambda, so the time from c* + delta to c* + Delta is
    log(Delta/delta)/lambda and the entropy production accumulated is
    sigma(c*)/lambda per decade.  lambda is set by the drift Jacobian, which is a
    sum over jump directions and so is untouched by the splitting; sigma is set by
    the channel decomposition, which is all the splitting is.  So in any dimension
    the divergence coefficient moves with the gauge and its verdict can reverse.
    """
    import json as _json
    from dataclasses import replace as _replace
    sys.path.insert(0, str(ROOT / "scripts"))
    from two_species_crn import SWITCH_REACTIONS, TwoSpeciesCRN
    from two_species_occupation import loaded

    kf = _json.loads((ROOT / "results" / "two_species_degeneracy.json")
                     .read_text())["kf_star"]
    rs = list(SWITCH_REACTIONS)
    rs[3] = _replace(rs[3], kf=kf)
    crn = TwoSpeciesCRN(tuple(rs))
    lo, saddle, hi = crn.wells_and_saddle(grid=np.linspace(0.1, 2.6, 9))

    base = {t: drift_jacobian(crn, c) for t, c in
            (("lo", lo), ("hi", hi), ("saddle", saddle))}
    print("=== the same divergence in two dimensions ===")
    for t, c in (("lo", lo), ("hi", hi), ("saddle", saddle)):
        ev = np.linalg.eigvals(base[t]).real
        print(f"  {t:>6}: c = ({c[0]:.4f},{c[1]:.4f}), drift eigenvalues "
              f"{ev[0]:+.4f}, {ev[1]:+.4f}")

    rows = []
    for tag, net in (("unsplit", crn),
                     ("loaded on x, 15.7 kT", loaded(crn, "x", 15.7)),
                     ("loaded on y, 15.7 kT", loaded(crn, "y", 15.7))):
        s_lo, s_hi = net.entropy_production(lo), net.entropy_production(hi)
        lam_lo = min(abs(np.linalg.eigvals(drift_jacobian(net, lo)).real))
        lam_hi = min(abs(np.linalg.eigvals(drift_jacobian(net, hi)).real))
        rows.append({"member": tag, "sigma_lo": s_lo, "sigma_hi": s_hi,
                     "div_lo": s_lo / lam_lo, "div_hi": s_hi / lam_hi,
                     "div_ratio": (s_lo / lam_lo) / (s_hi / lam_hi),
                     "jacobian_gap": max(
                         float(abs(drift_jacobian(net, c) - base[t]).max())
                         for t, c in (("lo", lo), ("hi", hi), ("saddle", saddle))),
                     "ldb": net.check_local_detailed_balance()})
        r = rows[-1]
        print(f"  {tag:<22} divergence {r['div_lo']:9.3f} / {r['div_hi']:8.3f}"
              f"   ratio {r['div_ratio']:7.3f}"
              f"   names the {'low' if r['div_ratio'] > 1 else 'high'} well")

    ratios = [r["div_ratio"] for r in rows]
    straddles = min(ratios) < 1.0 < max(ratios)
    print(f"  the ratio runs {min(ratios):.3f} to {max(ratios):.3f}"
          f" and {'straddles' if straddles else 'does not straddle'} unity,")
    print(f"  while the drift Jacobians agree to "
          f"{max(r['jacobian_gap'] for r in rows):.1e} (a difference step, not a model"
          f" difference) and local detailed balance holds to "
          f"{max(r['ldb'] for r in rows):.1e}.")
    return {"wells": [lo.tolist(), saddle.tolist(), hi.tolist()],
            "div_ratio_interval": [min(ratios), max(ratios)],
            "straddles_unity": bool(straddles), "rows": rows}


def main() -> None:
    print("=== the path entropy production of Cook-Endres Eq. (8), taken apart ===\n")
    out = {"fracs": {}}

    for frac in FRACS:
        proc = maxwell_point(frac)
        r1, r2, r3 = proc.roots
        crn = SchloglCRN(process=proc)
        print(f"--- Maxwell member frac = {frac:.2f}: roots "
              f"({r1:.4f}, {r2:.4f}, {r3:.4f}), depth difference "
              f"{proc.depth_difference():+.1e}")

        rec = {"roots": list(proc.roots), "depth_difference": proc.depth_difference()}
        for tag, well in (("lo", r1), ("hi", r3)):
            dI = action_change(proc, well, r2)
            lang = langevin_entropy(proc, well, r2)
            taut = -dI
            meds = [medium_entropy(crn, well, r2, e) for e in EPS]
            # a logarithmic divergence in eps has a constant difference per decade
            steps = np.diff(meds)
            coef_fit = float(np.mean(steps) / np.log(10.0))
            pred = divergence_coefficient(crn, well) + divergence_coefficient(crn, r2)
            rec[tag] = {"barrier": dI, "langevin": lang, "tautology": taut,
                        "medium_at_eps": dict(zip(map(str, EPS), meds)),
                        "divergence_fitted": coef_fit,
                        "divergence_predicted": pred,
                        "sigma_at_well": crn.entropy_production(well),
                        "sigma_at_saddle": crn.entropy_production(r2)}
            print(f"  {tag} -> saddle:  barrier I = {dI:+.6f}")
            print(f"      one-pair chain's exact medium EP = -Delta I = {taut:+.8f}")
            print(f"      Langevin form of Eq. (8)                    = {lang:+.8f}"
                  f"   (off by {lang - taut:+.2e})")
            print(f"      two-pair network, cut back by eps:", end="")
            for e, m in zip(EPS, meds):
                print(f"  {e:.0e}: {m:+.4f}", end="")
            print()
            print(f"      divergence per decade: fitted {coef_fit:+.6f}, "
                  f"predicted from sigma/|b'| {pred:+.6f}, "
                  f"relative gap {abs(coef_fit - pred)/abs(pred):.1e}")

        gap = rec["lo"]["barrier"] - rec["hi"]["barrier"]
        occ = proc.occupation_ratio()
        print(f"  action difference between the two directions {gap:+.1e}"
              f"  -> Fig. 3(b) predicts occupation ratio 1")
        print(f"  occupation ratio actually realised           {occ:.4f}\n")
        rec["action_gap"] = gap
        rec["occupation_ratio"] = occ
        out["fracs"][f"{frac:.2f}"] = rec

    # The gauge, on the member the paper leads with.
    frac = 0.30
    proc = maxwell_point(frac)
    r1, r2, r3 = proc.roots
    print(f"=== the gauge on the frac = {frac:.2f} member, lo -> saddle ===")
    base = SchloglCRN(process=proc)
    inv = {"barrier": action_change(proc, r1, r2),
           "langevin": langevin_entropy(proc, r1, r2)}
    rows = []
    for name in ("f_F0", "f_B0", "f_F2", "f_B2"):
        for s in SHARES:
            crn = SchloglCRN(process=proc, **{name: s})
            rows.append({"share": name, "value": s,
                         "divergence": divergence_coefficient(crn, r1),
                         "sigma_lo": crn.entropy_production(r1),
                         "sigma_hi": crn.entropy_production(r3),
                         "medium_1e-3": medium_entropy(crn, r1, r2, 1e-3),
                         "ldb": crn.check_local_detailed_balance()})
    divs = [r["divergence"] for r in rows]
    meds = [r["medium_1e-3"] for r in rows]
    print(f"  symmetric member: divergence coefficient "
          f"{divergence_coefficient(base, r1):.6f}")
    print(f"  over the family:  {min(divs):.6f} to {max(divs):.6f}"
          f"   (a factor of {max(divs)/min(divs):.1f})")
    print(f"  the path EP at a fixed cutoff moves with it: "
          f"{min(meds):+.4f} to {max(meds):+.4f}")
    print(f"  invariant to machine precision meanwhile:")
    print(f"      barrier I(S) - I(lo)     {inv['barrier']:+.9f}")
    print(f"      Langevin form of Eq. (8) {inv['langevin']:+.9f}")
    print(f"      worst local detailed balance over the scan "
          f"{max(r['ldb'] for r in rows):.1e}")

    out["gauge"] = {"frac": frac, **inv,
                    "divergence_symmetric": divergence_coefficient(base, r1),
                    "divergence_interval": [min(divs), max(divs)],
                    "divergence_factor": max(divs) / min(divs),
                    "medium_interval_at_1e-3": [min(meds), max(meds)],
                    "worst_ldb": max(r["ldb"] for r in rows),
                    "rows": rows}

    print()
    out["two_dimensional"] = two_dimensional_check()

    path = ROOT / "results" / "path_entropy.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
