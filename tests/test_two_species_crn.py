"""The two-species network, and the gauge argument made on it.

The point these tests defend is a single sentence: two networks that are
thermodynamically distinct, both mass-action, both satisfying local detailed
balance, can generate the same process and disagree about which of two equally
deep wells entropy production prefers.  Everything here is either a construction
identity, checked to machine precision, or exact sparse linear algebra.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from two_species_crn import (  # noqa: E402
    Reaction, SWITCH_WELLS, TwoSpeciesCRN, loaded_on)
import two_species_occupation as tso  # noqa: E402

RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def crn():
    return TwoSpeciesCRN()


@pytest.fixture(scope="module")
def degenerate():
    """The tuned member, its wells, and the occupation measured on the lattice."""
    d = json.loads((RESULTS / "two_species_degeneracy.json").read_text())
    rs = list(TwoSpeciesCRN().reactions)
    rs[d["knob_index"]] = replace(rs[d["knob_index"]], kf=d["kf_star"])
    wells = [np.array(w) for w in d["wells"]]
    return TwoSpeciesCRN(tuple(rs)), wells, d


# ---- the network is a network ------------------------------------------------

def test_one_way_reactions_are_refused():
    """An irreversible step has infinite affinity and no entropy production."""
    with pytest.raises(ValueError):
        Reaction(kf=1.0, kb=0.0, species="x")


def test_local_detailed_balance_is_structural(crn):
    """It holds for the default constants, and for any positive constants at all:
    that is what makes the split network's entropy production mean something."""
    assert crn.check_local_detailed_balance() < 1e-14

    rng = np.random.default_rng(20260729)
    for _ in range(8):
        rs = tuple(replace(r, kf=float(rng.uniform(0.01, 20.0)),
                           kb=float(rng.uniform(0.01, 20.0)))
                   for r in crn.reactions)
        assert TwoSpeciesCRN(rs).check_local_detailed_balance() < 1e-14


def test_bistable_and_not_a_gradient(crn):
    lo, saddle, hi = crn.wells_and_saddle()
    assert np.allclose(lo, SWITCH_WELLS[0], atol=1e-6)
    assert np.allclose(hi, SWITCH_WELLS[2], atol=1e-6)

    # Two sinks and one saddle.
    assert np.linalg.eigvals(crn.jacobian(lo)).real.max() < 0
    assert np.linalg.eigvals(crn.jacobian(hi)).real.max() < 0
    assert np.linalg.eigvals(crn.jacobian(saddle)).real.max() > 0

    # A gradient flow has a symmetric Jacobian; this one does not, at either well,
    # so the quasipotential is not the potential and the argument is not vacuous.
    assert min(abs(crn.vorticity(c)) for c in (lo, hi)) > 1e-2


def test_the_wells_are_ordered_oppositely_in_the_two_species(crn):
    """The ingredient one species cannot supply.  Sigma after loading on X is a
    function of x, after loading on Y a function of y; the two rank the wells
    oppositely only because the wells themselves are ordered oppositely."""
    lo, _, hi = crn.wells_and_saddle()
    assert hi[0] / lo[0] > 1.5
    assert lo[1] / hi[1] > 1.5


def test_the_reservoirs_are_actually_driven(crn):
    """All cycle affinities zero would be equilibrium, where sigma vanishes and
    there is nothing to argue about."""
    affinities = crn.cycle_affinities()
    assert affinities
    assert max(abs(a) for a in affinities.values()) > 0.1


# ---- the gauge ---------------------------------------------------------------

@pytest.mark.parametrize("psi", [0.5, 0.1, 0.02, 1e-4])
def test_splitting_preserves_the_four_jump_rates(crn, psi):
    """Exactly, at every concentration, for either species and any share."""
    for species in ("x", "y"):
        assert loaded_on(crn, species, psi=psi).totals_differ_from(crn) < 1e-12


def test_splitting_preserves_the_generator(crn):
    """Preserved rates are preserved rates only if the observer sees jumps and
    not reactions; check the assembled lattice generator entry by entry."""
    V = 40.0
    L = tso.lattice(crn, V).generator(V)
    for species in ("x", "y"):
        L_split = tso.lattice(loaded_on(crn, species), V).generator(V)
        scale = abs(L).max()
        assert abs(L_split - L).max() < 1e-12 * scale


def test_splitting_never_lowers_entropy_production(crn):
    """Dividing a reaction between two reservoirs at different potentials adds a
    non-negative term; the gauge buys its freedom by paying dissipation."""
    lo, _, hi = crn.wells_and_saddle()
    trivial = crn.split([(0.5, 0.5)] * len(crn.reactions))
    for c in (lo, hi):
        base = trivial.entropy_production(c)
        for species in ("x", "y"):
            assert loaded_on(crn, species).entropy_production(c) >= base - 1e-12


# ---- the argument ------------------------------------------------------------

def test_the_wells_are_degenerate(degenerate):
    """The tuned constant makes the exponential say nothing at all."""
    crn, wells, d = degenerate
    assert abs(d["g_star"]) < 1e-9
    assert crn.check_local_detailed_balance() < 1e-14
    lo, saddle, hi = crn.wells_and_saddle(grid=np.linspace(0.1, 2.6, 9))
    assert np.allclose(lo, wells[0], atol=1e-6)
    assert np.allclose(hi, wells[2], atol=1e-6)


def test_occupation_is_lopsided_and_volume_independent(degenerate):
    """Equal depth, unequal occupation: the low well carries about four and a half
    times the mass, and that number does not drift with V, which is what equal
    depth means and what makes it a prefactor."""
    _, _, d = degenerate
    ratios = [r["log_basin_ratio"] for r in d["rows"]]
    assert min(ratios) > 1.4                       # the low well, by a lot
    assert d["spread"] < 0.05                      # no residual exponential

    # The peak ratio, which is what Endres's delta approximation compares, does
    # drift with V: point probability is not occupation.
    peaks = [r["log_peak_ratio"] for r in d["rows"]]
    assert max(peaks) - min(peaks) > 3 * d["spread"]


def test_entropy_production_can_name_either_well(degenerate):
    """The whole argument.  On a family of networks generating one and the same
    process, with the wells exactly level and the occupation fixed at 4.45, the
    reachable interval of sigma_lo/sigma_hi straddles unity: the verdict of
    maximum entropy production is not a function of the process."""
    crn, wells, d = degenerate
    lo, _, hi = wells

    def sigma_ratio(species, psi):
        net = loaded_on(crn, species, psi=psi)
        assert net.totals_differ_from(crn) < 1e-12     # same process, always
        assert net.check_local_detailed_balance() < 1e-14
        return net.entropy_production(lo) / net.entropy_production(hi)

    low = sigma_ratio("x", 1e-5)
    high = sigma_ratio("y", 1e-5)
    assert low < 1.0 < high, (low, high)

    # And the cost of the member that sits exactly on unity is a few kT, not an
    # implausible one: this is a reachable network, not a limiting fiction.
    net = loaded_on(crn, "x", psi=1.789e-2)
    assert abs(net.entropy_production(lo) / net.entropy_production(hi) - 1.0) < 1e-3
    assert max(abs(a) for a in net.cycle_affinities().values()) < 12.0
