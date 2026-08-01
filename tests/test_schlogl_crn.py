"""The Schlogl no-go rests on three things being simultaneously true: the two wells
are exactly equally deep, the low one nevertheless holds most of the mass, and the
networks that disagree about entropy production are all legitimate.  Any one of them
failing turns the argument into its opposite, so each is pinned here rather than
inspected in a printout."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import transition_shift  # noqa: E402
from schlogl_crn import Schlogl, SchloglCRN, maxwell_point, symmetric

FRACS = [0.25, 0.30, 0.35, 0.40]
SHARES = [(0.5, 0.5, 0.5, 0.5), (0.9, 0.2, 0.5, 0.5),
          (0.3, 0.8, 0.7, 0.1), (0.05, 0.95, 0.95, 0.05)]


@pytest.mark.parametrize("frac", FRACS)
def test_maxwell_point_has_equal_depths(frac):
    """The whole argument is only interesting where the exponential cancels."""
    assert abs(maxwell_point(frac).depth_difference()) < 1e-12


@pytest.mark.parametrize("frac", FRACS)
def test_drift_vanishes_at_the_three_roots(frac):
    p = maxwell_point(frac)
    for r in p.roots:
        assert abs(float(p.drift(r))) < 1e-10 * p.k * r ** 3 + 1e-12
    # and the outer two are stable while the middle one is not
    assert p.drift_slope(p.roots[0]) < 0
    assert p.drift_slope(p.roots[1]) > 0
    assert p.drift_slope(p.roots[2]) < 0


@pytest.mark.parametrize("shares", SHARES)
def test_the_projected_process_does_not_move(shares):
    """No observer of X can tell the members of the family apart."""
    proc = maxwell_point(0.30)
    cs = np.linspace(0.3, 1.4, 53) * proc.roots[2]
    wp_ref, wm_ref = proc.birth_death(cs)
    net = SchloglCRN(proc, *shares)
    # the totals are what the generator sees, and they are rebuilt from channels
    tot_f = np.zeros_like(cs)
    tot_b = np.zeros_like(cs)
    for kf, kb, p in net.channels():
        tot_f += kf * cs ** p
        tot_b += kb * cs ** (p + 1)
    assert np.abs(tot_f - wp_ref).max() < 1e-12 * np.abs(wp_ref).max()
    assert np.abs(tot_b - wm_ref).max() < 1e-12 * np.abs(wm_ref).max()


@pytest.mark.parametrize("shares", SHARES)
def test_every_member_satisfies_local_detailed_balance(shares):
    """Each member has to be a physical network, not a bookkeeping split."""
    net = SchloglCRN(maxwell_point(0.30), *shares)
    assert net.check_local_detailed_balance() < 1e-12


@pytest.mark.parametrize("shares", SHARES)
def test_entropy_production_is_nonnegative_at_both_wells(shares):
    proc = maxwell_point(0.30)
    net = SchloglCRN(proc, *shares)
    assert net.entropy_production(proc.roots[0]) > 0.0
    assert net.entropy_production(proc.roots[2]) > 0.0


def test_the_network_cannot_be_brought_to_equilibrium():
    """A bistable projected process forces a drive: the class-0 total sits at
    equilibrium below the low well and the class-2 total above the high one, so
    the cycle joining them always carries an affinity."""
    for frac in FRACS:
        proc = maxwell_point(frac)
        S1, S2, S3 = symmetric(proc.roots)
        assert S3 / S2 < proc.roots[0]
        assert S1 > proc.roots[2]
        for shares in SHARES:
            aff = SchloglCRN(proc, *shares).cycle_affinities()
            assert abs(aff["A -> B"]) > 1e-6


@pytest.mark.parametrize("frac", [0.25, 0.30, 0.35])
def test_closed_form_matches_the_exact_chain(frac):
    """Where the barrier resolves the two wells, the amplitude plus the two
    Gaussian widths reproduce the exact stationary law."""
    rel, _, _ = maxwell_point(frac).check_closed_form()
    assert rel < 1e-4


def test_closed_form_degrades_when_the_wells_merge():
    """Stated as a limitation rather than discovered by a referee: at frac = 0.45
    the wells are a factor two apart and the Gaussians overlap."""
    rel, _, _ = maxwell_point(0.45).check_closed_form()
    assert rel > 1e-2


@pytest.mark.parametrize("frac", FRACS)
def test_entropy_production_names_the_wrong_well(frac):
    """The result the paper reports: at equal depth, sigma is larger at the high
    state while the low state carries the mass."""
    proc = maxwell_point(frac)
    net = SchloglCRN(proc)
    s_lo = net.entropy_production(proc.roots[0])
    s_hi = net.entropy_production(proc.roots[2])
    _, occupation, _ = proc.check_closed_form()
    assert s_hi > s_lo          # entropy production points at the high well
    assert occupation > 1.0     # the low well is the occupied one


@pytest.mark.parametrize("shares", SHARES)
def test_no_member_reverses_the_ranking(shares):
    """The gauge freedom moves sigma a great deal but never across equality here,
    which is why the one-species refutation has to be by error rather than by
    ambiguity."""
    proc = maxwell_point(0.30)
    net = SchloglCRN(proc, *shares)
    assert net.entropy_production(proc.roots[0]) \
        < net.entropy_production(proc.roots[2])


@pytest.mark.parametrize("frac", [0.30, 0.35, 0.40])
def test_transition_is_displaced_from_the_maxwell_point(frac):
    """The positive result: equal depth is not equal occupation, and the offset
    between the two is the prefactor, predicted with nothing fitted."""
    d = transition_shift.analyse(frac, [800.0, 1600.0])
    assert abs(d["maxwell_depth_residual"]) < 1e-12
    assert d["R_closed"] > 1.0                    # the low well already leads
    assert d["relative_error"] < 1e-3             # closed form matches the chain
    # At the true transition the wells are not equally deep; they are off by
    # log R / V, which is what pays for the prefactor.  The residue is the
    # O(1/V^2) term, so require it to shrink rather than to clear a fixed bar.
    errs = [abs(row["depth_at_transition"] * row["V"] / np.log(d["R_closed"]) - 1.0)
            for row in d["rows"]]
    assert errs[0] < 1e-2
    assert errs[-1] < 0.6 * errs[0]
