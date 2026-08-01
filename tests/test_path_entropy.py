"""The path criterion of Cook-Endres Eq. (8) has both failure modes of the old one.

What is asserted here, in the order the argument needs it:

  * the finite part of the path entropy production is the quasipotential.  On a chain
    with one reversible reaction local detailed balance forces log(w+/w-) = -I', so
    the path entropy production and the barrier are the same number and the criterion
    is circular;
  * the rest of it diverges, logarithmically, with the coefficient sigma(c*)/|b'(c*)|
    at each end -- sigma being exactly the steady-state entropy production the 2020
    paper retires.  The divergence is checked against that prediction, not asserted;
  * the divergent part is much larger than the finite part, so the path entropy
    production is mostly the piece that a gauge can move;
  * a gauge does move it, by more than a factor of ten, while the barrier and the
    Langevin form of Eq. (8) sit still to machine precision;
  * and on every equal-depth member the action difference vanishes, so the perfect
    correspondence of their Fig. 3(b) predicts equal occupation where the exact chain
    gives up to a factor of 34.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path_entropy import (action_change, divergence_coefficient,  # noqa: E402
                          langevin_entropy, medium_entropy)
from schlogl_crn import SchloglCRN, maxwell_point  # noqa: E402

FRACS = (0.30, 0.35, 0.40)


@pytest.mark.parametrize("frac", FRACS)
def test_one_pair_path_entropy_is_the_barrier(frac):
    """log(w+/w-) = -I' makes the two the same number, so one cannot test the other."""
    proc = maxwell_point(frac)
    r1, r2, _ = proc.roots
    # -Delta I by quadrature of I', against the same integral written as the medium
    # entropy production of a single pair: Int (-p) dc with p = I'.
    from scipy.integrate import quad
    med_one_pair = quad(lambda c: proc.log_rate_ratio(c), r1, r2,
                        limit=400, epsabs=1e-13, epsrel=1e-13)[0]
    assert med_one_pair == pytest.approx(-action_change(proc, r1, r2), abs=1e-12)


@pytest.mark.parametrize("frac", FRACS)
def test_path_entropy_diverges_at_the_predicted_rate(frac):
    """The divergence per decade of cutoff is sigma/|b'| summed over the two ends."""
    proc = maxwell_point(frac)
    r1, r2, _ = proc.roots
    crn = SchloglCRN(process=proc)
    eps = (1e-2, 1e-3, 1e-4, 1e-5)
    vals = [medium_entropy(crn, r1, r2, e) for e in eps]
    per_decade = float(np.mean(np.diff(vals)) / np.log(10.0))
    predicted = (divergence_coefficient(crn, r1) + divergence_coefficient(crn, r2))
    assert per_decade == pytest.approx(predicted, rel=5e-3)
    # steps of equal size are what a logarithm looks like
    steps = np.diff(vals)
    assert steps.std() / abs(steps.mean()) < 0.01


@pytest.mark.parametrize("frac", FRACS)
def test_the_divergent_part_dominates(frac):
    """The piece a gauge can move is orders of magnitude larger than the barrier."""
    proc = maxwell_point(frac)
    r1, r2, _ = proc.roots
    crn = SchloglCRN(process=proc)
    assert abs(medium_entropy(crn, r1, r2, 1e-3)) > 50.0 * abs(
        action_change(proc, r1, r2))


def test_gauge_moves_the_path_entropy_and_not_the_action():
    proc = maxwell_point(0.30)
    r1, r2, r3 = proc.roots
    barrier = action_change(proc, r1, r2)
    langevin = langevin_entropy(proc, r1, r2)

    divs, meds = [], []
    for name in ("f_F0", "f_B0", "f_F2", "f_B2"):
        for s in (1e-6, 1e-2, 0.5, 1 - 1e-2, 1 - 1e-6):
            crn = SchloglCRN(process=proc, **{name: s})
            # every member is a legitimate network
            assert crn.check_local_detailed_balance() < 1e-12
            divs.append(divergence_coefficient(crn, r1))
            meds.append(medium_entropy(crn, r1, r2, 1e-3))
            # the process is untouched: the drift and the rates are class totals
            assert action_change(crn.process, r1, r2) == pytest.approx(barrier,
                                                                      abs=1e-12)
            assert langevin_entropy(crn.process, r1, r2) == pytest.approx(langevin,
                                                                         abs=1e-12)
    assert max(divs) / min(divs) > 10.0
    assert max(meds) / min(meds) > 3.0


@pytest.mark.parametrize("frac,expected", [(0.25, 33.5971), (0.30, 13.3672),
                                          (0.35, 6.4590), (0.40, 3.3754),
                                          (0.45, 1.8255)])
def test_equal_action_unequal_occupation(frac, expected):
    """Their Fig. 3(b) predicts one; the chain gives these."""
    proc = maxwell_point(frac)
    r1, r2, r3 = proc.roots
    gap = action_change(proc, r1, r2) - action_change(proc, r3, r2)
    assert abs(gap) < 1e-12
    assert proc.occupation_ratio() == pytest.approx(expected, rel=2e-3)


def test_two_dimensional_divergence_reverses_its_verdict():
    """Not an artefact of one dimension, and the ratio crosses unity."""
    from path_entropy import two_dimensional_check
    rec = two_dimensional_check()
    assert rec["straddles_unity"]
    # lambda is a drift property and the drift is a sum over jump directions
    assert max(r["jacobian_gap"] for r in rec["rows"]) < 1e-06
    assert max(r["ldb"] for r in rec["rows"]) < 1e-12
    # and every member is dissipating: the divergence is real, not a rounding artefact
    assert min(min(r["sigma_lo"], r["sigma_hi"]) for r in rec["rows"]) > 1.0


def test_langevin_form_degrades_with_barrier_height():
    """Eq. (8)'s Langevin expression is only accurate for shallow wells."""
    errs = []
    for frac in (0.25, 0.35, 0.45):
        proc = maxwell_point(frac)
        r1, r2, _ = proc.roots
        taut = -action_change(proc, r1, r2)
        errs.append(abs(langevin_entropy(proc, r1, r2) - taut) / abs(taut))
    # monotone in the barrier, and percent-level on the deepest member here
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] > 0.02
