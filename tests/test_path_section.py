"""Independent re-derivation of the claims in the path-criterion section.

These duplicate `test_path_entropy.py` on purpose, and by a different route.  The
section as first drafted stated Eq. (27) with the numerator W+ - W- rather than
W- - W+, which is the untilted current rather than the tilted one; the two differ
by an overall sign, the conclusion happened to be quoted with the right sign
anyway, and nothing in the existing suite noticed because the stored `tautology`
field is defined in the generating script as -dI and so agrees with minus the
barrier by construction rather than by computation.  What follows recomputes the
integrals from the rate functions with trapezoid quadrature on a dense grid, so a
sign convention imported from the generating script cannot make a claim pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from schlogl_crn import SchloglCRN, maxwell_point  # noqa: E402

RESULTS = json.loads((ROOT / "results" / "path_entropy.json").read_text())
FRACS = sorted(RESULTS["fracs"], key=float)
LEGS = [(f, leg) for f in FRACS for leg in ("lo", "hi")]
SHARES = (1e-6, 1e-4, 1e-2, 0.1, 0.5, 0.9, 1 - 1e-2, 1 - 1e-4, 1 - 1e-6)


def legs_of(frac: str) -> dict[str, tuple[float, float]]:
    r1, r2, r3 = maxwell_point(float(frac)).roots
    return {"lo": (r1, r2), "hi": (r3, r2)}


def single_channel_path_entropy(proc, a: float, b: float, n: int = 400001) -> float:
    """Integral of the tilted current against its own affinity, from a to b.

    The tilted rates are the original pair exchanged, so the current is W- - W+,
    which is also the instanton velocity; the ratio is one and the integrand
    collapses to log(W+/W-).  Endpoints are trimmed because b vanishes there.
    """
    span = b - a
    c = np.linspace(a + 1e-9 * span, b - 1e-9 * span, n)
    wp, wm = proc.birth_death(c)
    current = wm - wp
    velocity = wm - wp
    return float(np.trapezoid(current * np.log(wp / wm) / velocity, c))


def coefficient(crn: SchloglCRN, c: float) -> float:
    """sigma(c*)/|b'(c*)| with b' by central difference, not via drift_slope."""
    h = 1e-6 * max(abs(c), 1.0)
    wp_p, wm_p = crn.process.birth_death(c + h)
    wp_m, wm_m = crn.process.birth_death(c - h)
    b_prime = ((wm_p - wp_p) - (wm_m - wp_m)) / (2.0 * h)
    return abs(crn.entropy_production(c) / b_prime)


@pytest.mark.parametrize("frac,leg", LEGS)
def test_the_finite_part_is_minus_the_barrier(frac, leg):
    """Eq. (27): on one channel the path entropy production is -Delta I exactly."""
    proc = maxwell_point(float(frac))
    a, b = legs_of(frac)[leg]
    got = single_channel_path_entropy(proc, a, b)
    barrier = RESULTS["fracs"][frac][leg]["barrier"]
    assert got == pytest.approx(-barrier, rel=1e-8)


@pytest.mark.parametrize("frac,leg", LEGS)
def test_the_sign_is_not_the_other_one(frac, leg):
    """The untilted current would give +Delta I, which is the error once made."""
    proc = maxwell_point(float(frac))
    a, b = legs_of(frac)[leg]
    span = b - a
    c = np.linspace(a + 1e-9 * span, b - 1e-9 * span, 400001)
    wp, wm = proc.birth_death(c)
    untilted = float(np.trapezoid((wp - wm) * np.log(wp / wm) / (wm - wp), c))
    barrier = RESULTS["fracs"][frac][leg]["barrier"]
    assert untilted == pytest.approx(+barrier, rel=1e-8)
    assert untilted != pytest.approx(-barrier, rel=1e-3)


@pytest.mark.parametrize("frac,leg", LEGS)
def test_the_divergence_coefficient_is_the_retired_quantity(frac, leg):
    """The fitted divergence is the steady-state EP over |b'|, summed over ends."""
    proc = maxwell_point(float(frac))
    crn = SchloglCRN(process=proc)
    a, b = legs_of(frac)[leg]
    predicted = coefficient(crn, a) + coefficient(crn, b)
    fitted = RESULTS["fracs"][frac][leg]["divergence_fitted"]
    assert predicted == pytest.approx(fitted, rel=3e-3)


@pytest.mark.parametrize("frac", FRACS)
def test_the_action_gap_vanishes(frac):
    """Their action term is identically zero on the equal-depth family."""
    legs = legs_of(frac)
    proc = maxwell_point(float(frac))
    lo = single_channel_path_entropy(proc, *legs["lo"])
    hi = single_channel_path_entropy(proc, *legs["hi"])
    assert lo == pytest.approx(hi, abs=1e-9 * max(abs(lo), 1e-9))
    assert abs(RESULTS["fracs"][frac]["action_gap"]) < 1e-12


@pytest.mark.parametrize("frac", FRACS)
def test_their_relation_predicts_unity_and_the_chain_does_not(frac):
    """With Q held constant Eq. (31) gives 1; the exact chains give up to 33.6."""
    ratio = RESULTS["fracs"][frac]["occupation_ratio"]
    assert ratio > 1.0
    assert abs(RESULTS["fracs"][frac]["action_gap"]) < 1e-12
    assert ratio == pytest.approx(
        maxwell_point(float(frac)).occupation_ratio(), rel=2e-2)


def test_the_gauge_moves_the_divergence_and_nothing_else():
    """The reported interval and factor, recomputed channel by channel."""
    proc = maxwell_point(0.30)
    r1, r2, _ = proc.roots
    coefs, ldbs = [], []
    for name in ("f_F0", "f_B0", "f_F2", "f_B2"):
        for s in SHARES:
            crn = SchloglCRN(process=proc, **{name: s})
            coefs.append(coefficient(crn, r1))
            ldbs.append(crn.check_local_detailed_balance())
    lo, hi = RESULTS["gauge"]["divergence_interval"]
    assert min(coefs) == pytest.approx(lo, rel=1e-6)
    assert max(coefs) == pytest.approx(hi, rel=1e-6)
    assert max(coefs) / min(coefs) == pytest.approx(
        RESULTS["gauge"]["divergence_factor"], rel=1e-6)
    # The barrier and local detailed balance are untouched by all of it.
    assert max(ldbs) < 1e-14
    barrier = single_channel_path_entropy(proc, r1, r2)
    assert barrier == pytest.approx(RESULTS["gauge"]["barrier"] * -1, rel=1e-8)


def test_the_langevin_error_is_monotone_in_the_barrier():
    """The approximation is worst where a selection criterion would be applied."""
    errors = []
    for frac in FRACS:
        m = RESULTS["fracs"][frac]["lo"]
        errors.append(abs((m["langevin"] - m["tautology"]) / m["tautology"]))
    assert all(a > b for a, b in zip(errors, errors[1:])), errors
    # The five values quoted in the text, to the precision quoted.
    for quoted, got in zip([2.8e-2, 5.7e-3, 8.6e-4, 6.5e-5, 8.7e-7], errors):
        assert got == pytest.approx(quoted, rel=0.03)
    # The upper leg is more accurate at every member, as the text asserts.
    for frac in FRACS:
        hi = RESULTS["fracs"][frac]["hi"]
        lo = RESULTS["fracs"][frac]["lo"]
        e_hi = abs((hi["langevin"] - hi["tautology"]) / hi["tautology"])
        e_lo = abs((lo["langevin"] - lo["tautology"]) / lo["tautology"])
        assert e_hi < e_lo


def test_the_two_dimensional_verdict_reverses_both_ways():
    """In two dimensions the gauge straddles unity for both forms of the rule."""
    rows = RESULTS["two_dimensional"]["rows"]
    div = [r["div_ratio"] for r in rows]
    sig = [r["sigma_lo"] / r["sigma_hi"] for r in rows]
    assert min(div) < 1.0 < max(div), div
    assert min(sig) < 1.0 < max(sig), sig
    # And it is the same process throughout: drift Jacobian and LDB are fixed.
    assert max(r["jacobian_gap"] for r in rows) < 1e-8
    assert max(r["ldb"] for r in rows) < 1e-14
