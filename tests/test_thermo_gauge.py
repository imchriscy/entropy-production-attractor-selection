"""The claim is that entropy production moves while the process does not.  Both halves
of that need locking down, because either one failing would silently turn the argument
into its opposite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from thermo_gauge import (epr_at_fixed_point, find_splits_for_target,
                          generator_is_unchanged, split_asymmetry,
                          splits_from_asymmetry)
from toggle import Toggle

MAXWELL = Toggle(1.960931, 2.0, 2.0, 3.0)


def test_asymmetry_is_nonnegative_and_vanishes_only_when_balanced():
    rng = np.random.default_rng(0)
    for theta, psi in rng.uniform(0.001, 0.999, size=(200, 2)):
        assert split_asymmetry(theta, psi) >= -1e-15

    for t in (0.05, 0.3, 0.5, 0.9):
        assert split_asymmetry(t, t) == pytest.approx(0.0, abs=1e-15)


def test_asymmetry_is_unbounded():
    """sigma has to be reachable at any magnitude, or 'tunable' overstates the case."""
    assert split_asymmetry(1 - 1e-09, 1e-09) > 20.0


def test_split_leaves_every_rate_untouched():
    pts = np.stack(np.meshgrid(np.linspace(0.05, 2.5, 12),
                               np.linspace(0.05, 2.5, 12),
                               indexing="ij"), axis=-1).reshape(-1, 2)
    splits = (splits_from_asymmetry(0.7), splits_from_asymmetry(1.3))
    assert generator_is_unchanged(MAXWELL, splits, pts) < 1e-14


def test_entropy_production_can_favour_either_well():
    lo, _, hi = MAXWELL.classify()
    got = {}
    for target in (0.5, 1.0, 2.0):
        splits_scalar, span = find_splits_for_target(MAXWELL, lo, hi, target)
        assert splits_scalar is not None, f"{target} outside {span}"
        A_x, A_y = splits_scalar
        splits = (splits_from_asymmetry(A_x) if A_x > 1e-12 else (0.5, 0.5),
                  splits_from_asymmetry(A_y) if A_y > 1e-12 else (0.5, 0.5))
        s_lo = epr_at_fixed_point(MAXWELL, lo, splits)
        s_hi = epr_at_fixed_point(MAXWELL, hi, splits)
        got[target] = s_lo / s_hi
        assert s_lo > 0 and s_hi > 0, "the point of this construction is sigma != 0"

    for target, ratio in got.items():
        assert ratio == pytest.approx(target, rel=1e-09)


def test_reachable_ratios_straddle_one():
    """If the interval sat on one side of 1, sigma would still pick a definite winner."""
    lo, _, hi = MAXWELL.classify()
    _, span = find_splits_for_target(MAXWELL, lo, hi, 1.0)
    assert span[0] < 1.0 < span[1]


def test_fixed_points_have_zero_entropy_production_without_a_split():
    """The gap this construction exists to close: undivided, the wells are dissipation
    free, which is what let a critic dismiss the gauge theorem as covering only sigma=0."""
    lo, _, hi = MAXWELL.classify()
    balanced = ((0.5, 0.5), (0.5, 0.5))
    assert epr_at_fixed_point(MAXWELL, lo, balanced) == pytest.approx(0.0, abs=1e-15)
    assert epr_at_fixed_point(MAXWELL, hi, balanced) == pytest.approx(0.0, abs=1e-15)
