"""The propensity convention changes the prefactor but not the conclusion.

These tests re-derive the claims of Sec. IV F independently of the script that
produced the numbers, because the defect they repair was precisely one of a
manuscript asserting something the code had not been asked to check.  In
particular the closed form is checked against quadrature, quadrature against an
exact chain built from the falling factorials themselves, and the direction of the
effect against the thing the paper actually claims.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mass_action_shift import (exact_chain_ratio, extrapolate,  # noqa: E402
                               shift_by_quadrature, shift_closed_form)
from schlogl_crn import maxwell_point  # noqa: E402

FRACS = (0.25, 0.30, 0.35, 0.40, 0.45)


@pytest.mark.parametrize("frac", FRACS)
def test_closed_form_matches_the_quadrature(frac):
    """dphi = (3/2)log(r3/r1) - log[W(r3)/W(r1)] is not an approximation."""
    sch = maxwell_point(frac)
    quadr = shift_by_quadrature(sch)
    closed = shift_closed_form(sch)
    assert abs(quadr - closed) <= 1e-12 * abs(quadr)


@pytest.mark.parametrize("frac", FRACS)
def test_the_collapse_uses_that_the_endpoints_are_fixed_points(frac):
    """The two logarithms collapse only because W+ = W- at r1 and r3."""
    sch = maxwell_point(frac)
    for r in (sch.roots[0], sch.roots[2]):
        wp, wm = sch.birth_death(r)
        assert abs(wp - wm) <= 1e-10 * wp


@pytest.mark.parametrize("frac,rtol", ((0.40, 3e-3), (0.45, 1e-2)))
def test_the_shift_predicts_an_exact_falling_factorial_chain(frac, rtol):
    """The asymptotic prediction is checked against a chain, not just algebra.

    Only the shallow members are testable this way: the deeper ones have barriers
    too large for the lattice to resolve both wells at these volumes.  The
    tolerance is looser on the last member because its barrier is 1.08e-3, small
    enough that a two-well asymptotic expansion is not trustworthy there -- the
    same breakdown Table I already reports for the density-dependent chain, where
    the closed form gives 1.826 against an exact-chain 1.679.  The test therefore
    pins the size of that breakdown rather than pretending it is absent.
    """
    sch = maxwell_point(frac)
    predicted = sch.occupation_ratio() * np.exp(shift_closed_form(sch))
    measured = extrapolate(sch, mass_action=True)
    assert abs(predicted - measured) <= rtol * predicted


@pytest.mark.parametrize("frac", FRACS)
def test_the_quasipotential_is_untouched_by_the_convention(frac):
    """Both chains share a deterministic limit, so the wells stay equally deep."""
    sch = maxwell_point(frac)
    assert abs(sch.depth_difference()) <= 1e-9


@pytest.mark.parametrize("frac", FRACS)
def test_every_member_moves_away_from_unity(frac):
    """The correction cannot rescue the criterion: it makes the gap wider."""
    sch = maxwell_point(frac)
    base = sch.occupation_ratio()
    shifted = base * np.exp(shift_closed_form(sch))
    assert shifted > base > 1.0


def test_the_deepest_member_nearly_doubles():
    """The headline of Sec. IV F, pinned so that a regression is visible."""
    sch = maxwell_point(0.25)
    factor = float(np.exp(shift_closed_form(sch)))
    assert 1.94 < factor < 1.95
    assert abs(sch.occupation_ratio() * factor - 65.267) < 1e-2


@pytest.mark.parametrize("frac", (0.40, 0.45))
def test_the_two_conventions_are_genuinely_different_chains(frac):
    """Guard against the two branches of `exact_chain_ratio` coinciding."""
    sch = maxwell_point(frac)
    scaled = exact_chain_ratio(sch, 800.0, mass_action=False)
    mass = exact_chain_ratio(sch, 800.0, mass_action=True)
    assert abs(mass - scaled) > 1e-3 * scaled
